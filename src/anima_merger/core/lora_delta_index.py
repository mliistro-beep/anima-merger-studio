"""The index from checkpoint weight keys to the LoRA modules that change them.

Built once for a checkpoint and one or more LoRAs, each with its own strength and block weights.
Only the DiT part is indexed. The text encoder modules are counted in `text_encoder_left_out`
so the caller can warn: what to do with them is decided by the step that bakes the LoRA.
Everything is immutable.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from anima_merger.core.arch import AnimaModel, manifest_between
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_delta_errors import (
    LoraFileMismatch,
    LoraGenerationMismatch,
    LoraTargetMismatch,
)
from anima_merger.core.lora_delta_shapes import check_factor_shapes
from anima_merger.core.lora_delta_source import LoraSource, MemoryRemap
from anima_merger.core.lora_delta_weight import effective_weight
from anima_merger.core.lora_format import LoraModule
from anima_merger.core.messages import message
from anima_merger.core.remap_lora_names import retarget_lora


@dataclass(frozen=True)
class LoraContribution:
    """One module of one LoRA that changes a checkpoint key."""

    source_index: int  # position of the LoRA in the sources given to the index
    module: LoraModule
    # strength times the block weight of the tensor; None when the weights copy the tensor,
    # which then gets no update from this module
    weight: float | None


@dataclass(frozen=True)
class TextEncoderLeftOut:
    """The text encoder modules of one LoRA that the index did not take."""

    source_index: int
    path: Path
    module_count: int


@dataclass(frozen=True, eq=False)
class LoraDeltaIndex:
    """Which LoRA modules change which tensor of the checkpoint."""

    sources: tuple[LoraSource, ...]
    # checkpoint file key -> contributions in the order of the sources; keys in file order
    by_key: Mapping[str, tuple[LoraContribution, ...]]
    text_encoder_left_out: tuple[TextEncoderLeftOut, ...]


def build_delta_index(
    header: SafetensorsHeader, model: AnimaModel, sources: Sequence[LoraSource]
) -> LoraDeltaIndex:
    """Index the DiT modules of `sources` by the key of the checkpoint tensor they change.

    `model` is the checkpoint recognized from `header`. The LoRAs must have been parsed against
    the profile of that checkpoint, be made for its generation (LoraGenerationMismatch
    otherwise, with the advice to remap) and their weights must be for its block count
    (BlockCountMismatch otherwise). The out x in size of every module must equal the shape of
    the checkpoint tensor
    and its ranks must agree with the shapes stored in the LoRA file; LoraTargetMismatch names
    the key otherwise (InvalidLoraFactors for damaged matrices).
    """
    if model.path != header.path:
        raise LoraFileMismatch(
            message(
                header.path,
                f"the checkpoint model was read from {str(model.path)!r}, not from this file",
                "Recognize the checkpoint from the header you give",
            )
        )
    found: dict[str, list[LoraContribution]] = {}
    left_out: list[TextEncoderLeftOut] = []
    for index, item in enumerate(sources):
        _check_generation(model, item)
        item.weights.ensure_for(model.profile)
        for module in item.parsed.modules:
            _check_module(header, model, item, module)
            weight = effective_weight(item.strength, item.weights, module.target)
            key = model.file_key(module.target.weight_key)
            found.setdefault(key, []).append(LoraContribution(index, module, weight))
        count = len(item.parsed.text_encoder_modules)
        if count:
            left_out.append(TextEncoderLeftOut(index, item.parsed.path, count))
    ordered = {key: tuple(found[key]) for key in model.keys if key in found}
    return LoraDeltaIndex(tuple(sources), MappingProxyType(ordered), tuple(left_out))


def _check_module(
    header: SafetensorsHeader, model: AnimaModel, item: LoraSource, module: LoraModule
) -> None:
    path = item.parsed.path
    target = module.target
    key = model.file_key(target.weight_key)
    if model.profile.lora_targets.get(target.module) != target or key not in header.tensors:
        raise LoraTargetMismatch(
            message(
                path,
                f"the module {target.module!r} has no tensor {key!r} in the checkpoint",
                "Use a LoRA made for the same generation of Anima as the checkpoint, or "
                "remap the LoRA to it first",
            )
        )
    down, up = item.header.tensors[module.down_key], item.header.tensors[module.up_key]
    check_factor_shapes(down.shape, up.shape, rank=module.rank, path=path, module=target.module)
    shape = header.tensors[key].shape
    if (up.shape[0], down.shape[1]) != shape:
        raise LoraTargetMismatch(
            message(
                path,
                f"the module {target.module!r} changes a matrix of {up.shape[0]} x "
                f"{down.shape[1]}, but the tensor {key!r} of the checkpoint has shape "
                f"{shape}",
                "Use a LoRA trained on the same model size as the checkpoint",
            )
        )


def _check_memory_remap(model: AnimaModel, item: LoraSource, marker: MemoryRemap) -> None:
    """Accept a smaller LoRA only if its modules are the remapped ones of its original (the marker
    cannot be used to bypass the generation check; it is not tied to the file bytes)."""
    wanted, path = model.block_count, item.parsed.path
    consistent = (
        marker.from_blocks == item.source_blocks < marker.to_blocks
        and marker.to_blocks == item.mapped_blocks == wanted
    )
    if consistent:
        expected = retarget_lora(
            marker.original, manifest_between(marker.from_blocks, wanted), model.profile
        )
        consistent = (
            item.parsed.modules == expected.modules
            and item.parsed.text_encoder_modules == marker.original.text_encoder_modules
            and item.parsed.path == marker.original.path
        )
    if not consistent:
        raise LoraGenerationMismatch(
            message(
                path,
                "the in-memory remap of this LoRA does not match the model: its modules are "
                f"not those of a LoRA made for {item.source_blocks} blocks moved to the "
                f"{wanted} blocks of the model",
                "Build the source again with LoraSource.remapped for this checkpoint",
            )
        )


def _check_generation(model: AnimaModel, item: LoraSource) -> None:
    """Refuse a LoRA made for another generation than the checkpoint's.

    A smaller one is accepted only through the in-memory remap marker (`_check_memory_remap`).
    """
    path, wanted = item.parsed.path, model.block_count
    made_for = item.source_blocks
    if item.remap is not None:
        _check_memory_remap(model, item, item.remap)
        return
    if made_for == wanted and item.mapped_blocks == wanted:
        return
    if made_for < wanted:
        raise LoraGenerationMismatch(
            message(
                path,
                f"the LoRA was made for {made_for} blocks, but the model has {wanted}; its "
                "blocks would land on other layers",
                f"Remap the LoRA first (anima-merger remap LORA --out FILE --blocks {wanted}) "
                "and use the remapped file",
            )
        )
    raise LoraGenerationMismatch(
        message(
            path,
            f"the LoRA was made for {made_for} blocks (read as {item.mapped_blocks}), but the "
            f"model has {wanted}",
            "A LoRA cannot be remapped to a smaller model. Use a LoRA made for a model with "
            f"{wanted} blocks",
        )
    )
