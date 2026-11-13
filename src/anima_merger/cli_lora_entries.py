"""The LoRAs of the command line as merge entries, shared by `lora-merge` and `compat`; `bake`
uses only the default strength and the error, because it reads the weights for its checkpoint.

Order: read the header of every `--lora` (strength 1 when none was given) without block weights,
let `prepare_merge` fix the generation they end in, then read each weights text against that
generation. A failure names the position of the LoRA and its file. Imported only by commands that
already load torch.
"""

from dataclasses import replace
from pathlib import Path

from anima_merger.cli_lora_groups import LoraGroup
from anima_merger.cli_merge_usage import DEFAULT_GLOBAL_WEIGHT
from anima_merger.cli_run import failure_text
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.lora_merge_prepare import PreparedMerge, PreparedMergeLora
from anima_merger.core.lora_merge_request import MergeEntry
from anima_merger.core.weights_errors import WeightsError
from anima_merger.core.weights_text import parse_weights

DEFAULT_STRENGTH = 1.0


class LoraInputError(AnimaMergerError):
    """One of the LoRAs of the command line could not be read or understood."""


def read_entry(number: int, group: LoraGroup) -> MergeEntry:
    """The entry of a group, without weights yet; a failure names the position and file."""
    try:
        strength = DEFAULT_STRENGTH if group.strength is None else group.strength
        return MergeEntry(read_header(group.path), strength, None, group.source_blocks)
    except (AnimaMergerError, OSError) as exc:
        raise LoraInputError(f"LoRA {number} ({group.path.name}): {failure_text(exc)}") from exc


def base_header(path: Path | None) -> SafetensorsHeader | None:
    """The header of the `--base` checkpoint, or None when none was given."""
    if path is None:
        return None
    try:
        return read_header(path)
    except (AnimaMergerError, OSError) as exc:
        raise LoraInputError(f"base checkpoint ({path.name}): {failure_text(exc)}") from exc


def _deciding_lora(prepared: PreparedMerge) -> str:
    """`LoRA N (name)` of the first LoRA made for the generation the merge ends in (the target
    is the largest generation among the LoRAs, so there always is one)."""
    number, item = next(
        (n, item)
        for n, item in enumerate(prepared.loras, start=1)
        if item.made_for == prepared.target_blocks
    )
    return f"LoRA {number} ({item.entry.header.path.name})"


def _fits_own_generation(text: str, item: PreparedMergeLora) -> bool:
    """True when the weights text is valid for the generation the LoRA was made for."""
    try:
        parse_weights(build_profile(GENERATIONS[item.made_for]), text)
    except WeightsError:
        return False
    return True


def weighted_entry(
    number: int, entry: MergeEntry, group: LoraGroup, prepared: PreparedMerge
) -> MergeEntry:
    """The entry with its block weights, read for the generation the LoRAs end in.

    When the text is wrong only because they end in a larger generation than the one of this
    LoRA (it would fit the LoRA's own), the error says which LoRA decided the generation; any
    other mistake is told plainly.
    """
    text = DEFAULT_GLOBAL_WEIGHT if group.weights is None else group.weights
    try:
        weights = parse_weights(prepared.profile, text)
    except WeightsError as exc:
        problem = f"LoRA {number} ({group.path.name}): {exc}"
        if _fits_own_generation(text, prepared.loras[number - 1]):
            target = prepared.target_blocks
            problem = (
                f"{problem.rstrip('.')}. The merge ends in {target} blocks because of "
                f"{_deciding_lora(prepared)}, so the weights must be written for {target} blocks"
            )
        raise LoraInputError(problem) from exc
    return replace(entry, weights=weights)
