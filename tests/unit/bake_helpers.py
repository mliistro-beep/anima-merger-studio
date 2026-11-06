"""Helpers of the bake tests: tiny checkpoints and LoRAs, a request, and an independent oracle.

The oracle reads the files with the reference safetensors library and computes in float64 the
tensors a bake must give: W + sum of strength * block weight * (alpha / rank) * (up @ down). It
knows the kohya and PEFT key names from the synthetic generator, not from the code under test.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_apply import BakeRequest, BakeResult, LoraEntry, bake_loras
from anima_merger.core.weights import BlockWeights
from tests.synthetic import (
    DEFAULT_RANK,
    PREFIX_BASE,
    kohya_module_name,
    lora_modules,
    write_checkpoint,
    write_lora,
)
from tests.unit.conversion_helpers import reference_tensors


def make_checkpoint(
    folder: Path,
    name: str = "ckpt.safetensors",
    *,
    blocks: int = 28,
    dtype: str = "F32",
    prefix: str = PREFIX_BASE,
    seed: int = 1,
    metadata: dict[str, str] | None = None,
) -> Path:
    return write_checkpoint(
        folder / name,
        blocks=blocks,
        dtype=dtype,  # type: ignore[arg-type]
        prefix=prefix,
        values="random",
        seed=seed,
        metadata=metadata,
    )


def make_lora(
    folder: Path,
    name: str = "lora.safetensors",
    *,
    blocks: int = 28,
    fmt: str = "kohya",
    modules: str = "standard",
    rank: int = DEFAULT_RANK,
    alpha: float | None = None,
    seed: int = 2,
    text_encoder: bool = False,
    metadata: dict[str, str] | None = None,
) -> Path:
    return write_lora(
        folder / name,
        blocks=blocks,
        fmt=fmt,  # type: ignore[arg-type]
        modules=modules,  # type: ignore[arg-type]
        rank=rank,
        alpha=alpha,
        dtype="F32",
        values="random",
        seed=seed,
        text_encoder=text_encoder,
        metadata=metadata,
    )


def default_weights(ckpt: Path) -> BlockWeights:
    return BlockWeights(detect_anima(read_header(ckpt)).profile)


def entry(
    ckpt: Path,
    lora: Path,
    strength: float = 1.0,
    weights: BlockWeights | None = None,
    source_blocks: int | None = None,
) -> LoraEntry:
    return LoraEntry(
        read_header(lora),
        strength,
        default_weights(ckpt) if weights is None else weights,
        source_blocks,
    )


def request_for(ckpt: Path, entries: Sequence[LoraEntry], **options: Any) -> BakeRequest:
    return BakeRequest(read_header(ckpt), tuple(entries), **options)


def bake(
    folder: Path,
    ckpt: Path,
    entries: Sequence[LoraEntry],
    *,
    name: str = "out.safetensors",
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    protected: Sequence[Path] = (),
    **options: Any,
) -> tuple[BakeResult, Path]:
    dest = folder / name
    result = bake_loras(
        request_for(ckpt, entries, **options),
        dest,
        protected=list(protected),
        progress=progress,
        cancel=cancel,
    )
    return result, dest


@dataclass(frozen=True)
class OracleLora:
    """What the oracle needs to know about one LoRA of a bake."""

    path: Path
    blocks: int  # blocks of the LoRA file
    fmt: str = "kohya"
    modules: str = "standard"
    strength: float = 1.0
    block_weights: Mapping[int, float] = field(default_factory=dict)  # block -> weight
    components: Mapping[str, float] = field(default_factory=dict)  # component -> factor
    block_map: Callable[[int], int] | None = None  # block of the LoRA -> block of the checkpoint


def _component(path: str) -> str:
    if "adaln_modulation" in path:
        return "adaln"
    return next(c for c in ("self_attn", "cross_attn", "mlp") if c in path)


_BLOCK = re.compile(r"^blocks\.(\d+)\.")


def expected_updates(ckpt: Path, loras: Sequence[OracleLora]) -> dict[str, torch.Tensor]:
    """checkpoint file key -> W + the updates of every LoRA, in float64."""
    result = {k: v.double() for k, v in reference_tensors(ckpt).items()}
    prefix = next(k for k in result if k.endswith("x_embedder.proj.1.weight")).removesuffix(
        "x_embedder.proj.1.weight"
    )
    for item in loras:
        tensors = reference_tensors(item.path)
        for module in lora_modules(item.blocks, modules=item.modules):  # type: ignore[arg-type]
            match = _BLOCK.match(module.path)
            assert match is not None
            block = int(match.group(1))
            if item.fmt == "kohya":
                stem = kohya_module_name(module)
                down, up = tensors[f"{stem}.lora_down.weight"], tensors[f"{stem}.lora_up.weight"]
                alpha = float(tensors[f"{stem}.alpha"])
            else:
                stem = f"diffusion_model.{module.path}"
                down, up = tensors[f"{stem}.lora_A.weight"], tensors[f"{stem}.lora_B.weight"]
                alpha = float(down.shape[0])
            target = block if item.block_map is None else item.block_map(block)
            weight = (
                item.strength
                * item.block_weights.get(target, 1.0)
                * item.components.get(_component(module.path), 1.0)
            )
            scale = alpha / down.shape[0]
            key = prefix + _BLOCK.sub(f"blocks.{target}.", module.path) + ".weight"
            result[key] = result[key] + weight * scale * (up.double() @ down.double())
    return result


def retyped(source: Path, dest: Path, changes: dict[str, str]) -> Path:
    """A copy of a float32 checkpoint in which the tensors of `changes` (key -> dtype) are stored
    as F64 (the same values) or I64 (zeros)."""
    from tests.st_files import write_safetensors
    from tests.unit.conversion_helpers import stored

    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for key, (dtype, shape, raw) in stored(source).items():
        kind = changes.get(key, dtype)
        tensors[key] = (kind, shape)
        if kind == "F64":
            values = torch.frombuffer(bytearray(raw), dtype=torch.float32)
            data[key] = values.double().numpy().tobytes()
        elif kind == "I64":
            data[key] = bytes(8 * (len(raw) // 4))
        else:
            data[key] = raw
    return write_safetensors(dest, tensors, data=data)


def mixed_types(source: Path, dest: Path, kinds: dict[str, str]) -> Path:
    """A copy of a float32 checkpoint whose tensors with a key containing the marker (the value
    of `kinds`) are stored as the dtype that is its key (BF16 or F16); the others stay F32."""
    from tests.st_files import write_safetensors
    from tests.unit.conversion_helpers import stored

    torch_types = {"BF16": torch.bfloat16, "F16": torch.float16}
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {}
    data: dict[str, bytes] = {}
    for key, (dtype, shape, raw) in stored(source).items():
        kind = next((k for k, marker in kinds.items() if f".{marker}" in key), dtype)
        tensors[key] = (kind, shape)
        if kind == dtype:
            data[key] = raw
        else:
            values = torch.frombuffer(bytearray(raw), dtype=torch.float32)
            data[key] = values.to(torch_types[kind]).view(torch.int16).numpy().tobytes()
    return write_safetensors(dest, tensors, data=data)
