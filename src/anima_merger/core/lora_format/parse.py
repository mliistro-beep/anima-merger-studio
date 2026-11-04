"""parse_lora: read the modules of a LoRA file against an architecture profile.

Only the header is used, plus one open of the file to read all the alpha tensors. Reading the
weights and applying them are separate steps. Alphas follow ComfyUI (alpha.py). The text encoder
part (`lora_te_*`) is read like the DiT part, against the profile of Anima's text encoder, with
sizes of its own.
"""

from collections.abc import Mapping
from types import MappingProxyType

from anima_merger.core.arch import ArchProfile, TextEncoderProfile, build_text_encoder_profile
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_format.alpha import metadata_alpha, read_alphas, resolve_alpha
from anima_merger.core.lora_format.errors import IncompleteLoraModule, LoraKeyMismatch
from anima_merger.core.lora_format.keys import (
    ModuleKeys,
    resolve_modules,
    resolve_text_encoder,
    scan_keys,
)
from anima_merger.core.lora_format.model import LoraFileFormat, LoraModule, ParsedLora
from anima_merger.core.lora_format.shapes import LoraLayout, fit_sizes, module_rank
from anima_merger.core.messages import count_phrase, message

_DAMAGED = "The file is damaged or was cut when it was saved or copied. Save or download it again"


def parse_lora(
    header: SafetensorsHeader,
    profile: ArchProfile,
    text_encoder: TextEncoderProfile | None = None,
) -> ParsedLora:
    """The modules, ranks and alphas of a plain LoRA file (kohya or PEFT format).

    `text_encoder` is the profile of the text encoder part; the default is Anima's Qwen3 0.6B.
    A file with only text encoder keys gives no DiT modules. Sizes are derived from the LoRA
    itself, for each part apart, and every module must agree. Failures are LoraFormatError
    subclasses; the message names the file and what to do. A caller must catch LoraFormatError
    subclasses, FileChanged (the file was replaced or cut after its header was read; it is
    not translated) and OSError (reading the alpha tensors; unchanged).
    """
    path = header.path
    if not header.tensors:
        raise LoraKeyMismatch(
            message(path, "the file has no tensors", "Check that it is the right file")
        )
    te_profile = build_text_encoder_profile() if text_encoder is None else text_encoder
    scan = scan_keys(path, header.tensors)
    fmt: LoraFileFormat = scan.file_format or "kohya"
    resolved = resolve_modules(path, profile, scan)
    te_resolved = resolve_text_encoder(path, te_profile, scan)
    # Module paths of the two parts never meet (`blocks.` against `model.layers.`).
    pairs = _complete_pairs(header, {**resolved, **te_resolved})
    alpha_keys = [keys.alpha for _, _, keys in pairs.values() if keys.alpha is not None]
    alphas = read_alphas(header, alpha_keys)
    written, unreadable = metadata_alpha(header.metadata)

    modules, sizes = _read_modules(header, profile, pairs, alphas)
    te_modules, te_sizes = _read_modules(header, te_profile, pairs, alphas)
    return ParsedLora(
        path=path,
        file_format=fmt,
        modules=modules,
        text_encoder_modules=te_modules,
        sizes=MappingProxyType(sizes),
        text_encoder_sizes=MappingProxyType(te_sizes),
        metadata_alpha=written,
        metadata_alpha_unreadable=unreadable,
        metadata=header.metadata,
    )


def _read_modules(
    header: SafetensorsHeader,
    layout: LoraLayout,
    pairs: Mapping[str, tuple[str, str, ModuleKeys]],
    alphas: Mapping[str, float],
) -> tuple[tuple[LoraModule, ...], dict[str, int]]:
    """The modules of one part in layout order, and the sizes they agree on."""
    modules: list[LoraModule] = []
    sizes: dict[str, int] = {}
    for module, target in layout.lora_targets.items():
        if module not in pairs:
            continue
        down_key, up_key, keys = pairs[module]
        down, up = header.tensors[down_key], header.tensors[up_key]
        rank = module_rank(header.path, target, down, up)
        sizes = fit_sizes(header.path, layout, target, up.shape[0], down.shape[1], sizes)
        alpha, source = resolve_alpha(keys, rank, alphas)
        modules.append(LoraModule(target, down_key, up_key, keys.alpha, rank, alpha, source))
    return tuple(modules), sizes


def _complete_pairs(
    header: SafetensorsHeader,
    resolved: Mapping[str, tuple[str, ModuleKeys]],
) -> dict[str, tuple[str, str, ModuleKeys]]:
    """module path -> (down key, up key, keys); every module needs both tensors."""
    pairs: dict[str, tuple[str, str, ModuleKeys]] = {}
    halves: list[str] = []
    for module, (_, keys) in resolved.items():
        if keys.down is None or keys.up is None:
            halves.append(module)
        else:
            pairs[module] = (keys.down, keys.up, keys)
    if halves:
        raise IncompleteLoraModule(
            message(
                header.path,
                count_phrase(
                    "module without both lora_down and lora_up (or lora_A and lora_B) tensors",
                    "modules without both lora_down and lora_up (or lora_A and lora_B) tensors",
                    halves,
                ),
                _DAMAGED,
            )
        )
    return pairs
