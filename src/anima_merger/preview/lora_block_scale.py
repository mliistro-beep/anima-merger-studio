"""The scale of some blocks of a LoRA, applied while the LoRA is read.

sd-scripts applies a LoRA with one strength for the whole file. To give some blocks another
strength, the generation script multiplies the `lora_up` tensor of every module of those blocks
by the value as the file is read (the update of a module is `up @ down`, so it is multiplied by
the same value). The pure part is here, so that it is tested without torch: which key belongs to
which block, and the new tensors. The blocks come from the architecture profile of the
generation (`core/arch`), never from the text of a key.

The keys are the kohya ones sd-scripts reads (`lora_unet_blocks_N_<module>.lora_up.weight`); a
PEFT file is renamed first (`lora_keys.py`), so the scaling runs after that renaming. A scaling
that does not change exactly the blocks asked for is an error, never an image of the unscaled
LoRA.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message
from anima_merger.preview.lora_keys import kohya_names
from anima_merger.preview.request import GenerationRequest

UP_SUFFIX = ".lora_up.weight"
_SHOWN_BLOCKS = 8


class BlockScaleError(AnimaMergerError):
    """The scale of the blocks of a LoRA could not be applied; the message says what to do."""


@dataclass(frozen=True)
class LoraBlockScaling:
    """What the script does to one LoRA file: multiply the `lora_up` of `blocks` by `value`.
    `path` is the file as sd-scripts is given it, `block_count` the blocks of the checkpoint."""

    path: str
    blocks: tuple[int, ...]
    value: float
    block_count: int


def scalings_of(request: GenerationRequest) -> tuple[LoraBlockScaling, ...]:
    """The scalings of the LoRAs of `request` that have a block scale, in their order."""
    return tuple(
        LoraBlockScaling(
            str(lora.path), lora.block_scale.blocks, lora.block_scale.value, request.blocks
        )
        for lora in request.loras
        if lora.block_scale is not None
    )


def _by_kohya(block_count: int) -> Mapping[str, Any]:
    generation = GENERATIONS.get(block_count)
    if generation is None:
        known = ", ".join(str(count) for count in GENERATIONS)
        raise BlockScaleError(
            f"a LoRA cannot be scaled by block for a model of {block_count} blocks: only "
            f"models of {known} blocks are known. Use a standard Anima checkpoint"
        )
    return build_profile(generation).lora_by_kohya


def block_of_key(key: str, block_count: int) -> int | None:
    """The main block of the `lora_up` key `key` (kohya name) in a model of `block_count`
    blocks, or None for any other key (a down weight, an alpha, a module outside the main
    blocks, a name that is not one of the model's modules)."""
    if not key.endswith(UP_SUFFIX):
        return None
    target = _by_kohya(block_count).get(key.removesuffix(UP_SUFFIX))
    return None if target is None else target.block


def touched_blocks(keys: Iterable[str], block_count: int) -> tuple[int, ...]:
    """The main blocks that have a `lora_up` among `keys` (the names of a LoRA file, PEFT ones
    renamed as the script renames them), in increasing order: the blocks `scale_lora_tensors`
    can scale, found with the same `block_of_key`, so that the plan and the script cannot
    differ. BlockScaleError for a generation that is not known."""
    names = list(keys)
    renamed = kohya_names(names)
    found = {block_of_key(renamed.get(key, key), block_count) for key in names}
    return tuple(sorted(block for block in found if block is not None))


def _list(blocks: list[int]) -> str:
    shown = ", ".join(str(block) for block in blocks[:_SHOWN_BLOCKS])
    return shown + (", ..." if len(blocks) > _SHOWN_BLOCKS else "")


def scale_lora_tensors[T](tensors: Mapping[str, T], scaling: LoraBlockScaling) -> dict[str, T]:
    """The tensors of the LoRA with the `lora_up` of the blocks of `scaling` multiplied by its
    value (the others as they are, the given mapping unchanged). BlockScaleError when the blocks
    that were found are not exactly the blocks asked for."""
    wanted = set(scaling.blocks)
    found: set[int] = set()
    scaled: dict[str, T] = {}
    for key, tensor in tensors.items():
        block = block_of_key(key, scaling.block_count)
        if block in wanted:
            found.add(block)
            multipliable: Any = tensor
            scaled[key] = multipliable * scaling.value
        else:
            scaled[key] = tensor
    missing = sorted(wanted - found)
    if missing:
        raise BlockScaleError(
            message(
                Path(scaling.path),
                f"the LoRA has no weights in the blocks {_list(missing)} (or its keys were not "
                "renamed to the names sd-scripts reads), so the scale would change nothing "
                "there and the image would be the unscaled one. Nothing was generated",
                "Choose blocks the LoRA has weights in, or run 'anima-merger analyze' on the file",
            )
        )
    return scaled
