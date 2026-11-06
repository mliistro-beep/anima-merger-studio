"""Listing of the real model files that the integration tests may open.

Only files whose name ends in ".safetensors" (any letter case) are listed. Partial downloads
("*.safetensors.part0", "*.safetensors.joining", ...) and anything else are never returned, so
no test reads them.

Files are classified from the content of the header (never from the file size): an Anima
checkpoint has the llm_adapter marker key under one of the two known prefixes; a LoRA has kohya
keys (lora_unet_ / lora_te_) or PEFT keys (.lora_A. / .lora_B.).
"""

import re
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from anima_merger.core.io import SafetensorsHeader, read_header
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE, LoraFormat, ModuleSet

SUFFIX = ".safetensors"
ANIMA_MARKER = "llm_adapter.blocks.0.cross_attn.q_proj.weight"
PREFIXES = (PREFIX_BASE, PREFIX_AESTHETIC)
# The opaque subtree of Anima-3.8B v1.1 (Semantic Connector), under the checkpoint prefix.
CONNECTOR_SUBTREE = "anima_v2_connector."
# The text encoder of Anima (Qwen3 0.6B base): keys under "model.", 28 layers, hidden width 1024.
# Wider Qwen3 files (1.7B, 4B, the vision-language one) have other widths or other key names.
TEXT_ENCODER_EMBED = "model.embed_tokens.weight"
TEXT_ENCODER_LAYERS = 28
TEXT_ENCODER_WIDTH = 1024
_TE_LAYER = re.compile(r"^model\.layers\.(\d+)\.")
_KOHYA_STARTS = ("lora_unet_", "lora_te_")
_PEFT_PARTS = (".lora_A.", ".lora_B.")
_LORA_BLOCK = re.compile(r"^(?:lora_unet_|diffusion_model\.)blocks[_.](\d+)[_.]")


def safetensors_files(dirs: tuple[Path, ...]) -> list[Path]:
    """Sorted, de-duplicated regular files whose name ends in ".safetensors" (any letter case)
    under `dirs`, recursively."""
    return sorted(
        {p for d in dirs for p in d.rglob("*") if p.name.lower().endswith(SUFFIX) and p.is_file()}
    )


@cache
def real_headers(dirs: tuple[Path, ...]) -> tuple[SafetensorsHeader, ...]:
    """Headers of every listed file, read once per run (only the headers, never tensor data).

    A file whose header does not parse raises: tests/integration/test_io_header_real.py is the
    one that reports unreadable files, here they would hide a file from the comparison.
    """
    return tuple(read_header(path) for path in safetensors_files(dirs))


def checkpoint_prefix(header: SafetensorsHeader) -> str | None:
    """The key prefix of an Anima checkpoint (the marker key under it exists), else None."""
    return next((p for p in PREFIXES if p + ANIMA_MARKER in header.tensors), None)


def is_text_encoder(header: SafetensorsHeader) -> bool:
    """True for a Qwen3 0.6B text encoder file (embedding of width 1024 and 28 layers)."""
    embed = header.tensors.get(TEXT_ENCODER_EMBED)
    if embed is None or len(embed.shape) != 2 or embed.shape[1] != TEXT_ENCODER_WIDTH:
        return False
    layers = {m.group(1) for k in header.tensors if (m := _TE_LAYER.match(k))}
    return len(layers) == TEXT_ENCODER_LAYERS


def count_blocks(header: SafetensorsHeader, prefix: str) -> int:
    """Number of distinct main blocks (`<prefix>blocks.N.`) of a checkpoint."""
    start = prefix + "blocks."
    return len(
        {name[len(start) :].split(".", 1)[0] for name in header.tensors if name.startswith(start)}
    )


def connector_keys(header: SafetensorsHeader, prefix: str) -> tuple[str, ...]:
    """The keys of the Semantic Connector subtree (`<prefix>anima_v2_connector.`), in file order."""
    start = prefix + CONNECTOR_SUBTREE
    return tuple(name for name in header.tensors if name.startswith(start))


@dataclass(frozen=True)
class LoraSpec:
    """What a LoRA header says about itself, in the terms of lora_layout and write_lora."""

    fmt: LoraFormat
    modules: ModuleSet
    text_encoder: bool
    blocks: int  # distinct main blocks the LoRA touches (a remapped LoRA may skip some)
    block_indices: frozenset[int]  # indices of the main blocks it touches
    highest_block: int  # index of the highest main block it touches (-1 if none)
    rank: int
    dtype: str  # of the down/up (A/B) weights; they must all share one
    alpha_dtype: str | None  # of the kohya alpha tensors (shape ()); None if there are none

    @property
    def kind(self) -> tuple[LoraFormat, ModuleSet, bool]:
        """The (format, module set, text encoder) triple that selects the generator layout."""
        return (self.fmt, self.modules, self.text_encoder)


def lora_key_block(key: str) -> int | None:
    """The main block a LoRA key belongs to (kohya or PEFT names), None outside the blocks."""
    match = _LORA_BLOCK.match(key)
    return None if match is None else int(match.group(1))


def _is_lora_key(key: str) -> bool:
    return key.startswith(_KOHYA_STARTS) or any(part in key for part in _PEFT_PARTS)


def lora_spec(header: SafetensorsHeader) -> LoraSpec | None:
    """Describe a LoRA from its header, or None if it is not a LoRA (a checkpoint is not)."""
    keys = list(header.tensors)
    if checkpoint_prefix(header) is not None or not any(_is_lora_key(k) for k in keys):
        return None
    fmt: LoraFormat = "kohya" if any(k.startswith(_KOHYA_STARTS) for k in keys) else "peft"
    modules: ModuleSet = "with_adaln" if any("adaln_modulation" in k for k in keys) else "standard"
    blocks = {int(m.group(1)) for k in keys if (m := _LORA_BLOCK.match(k))}
    down = [
        t for k, t in header.tensors.items() if k.endswith((".lora_down.weight", ".lora_A.weight"))
    ]
    weights = {t.dtype for t in header.tensors.values() if t.shape != ()}
    alphas = {t.dtype for t in header.tensors.values() if t.shape == ()}
    if len(weights) != 1 or len(alphas) > 1 or not down:
        raise ValueError(f"{header.path}: unexpected dtypes {sorted(weights)} / {sorted(alphas)}")
    return LoraSpec(
        fmt=fmt,
        modules=modules,
        text_encoder=any(k.startswith("lora_te_") for k in keys),
        blocks=len(blocks),
        block_indices=frozenset(blocks),
        highest_block=max(blocks, default=-1),
        rank=down[0].shape[0],
        dtype=next(iter(weights)),
        alpha_dtype=next(iter(alphas), None),
    )
