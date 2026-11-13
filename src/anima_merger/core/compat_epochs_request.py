"""What an epoch comparison is asked to do: 2 to 30 epochs of one LoRA, and optionally a base.

Each epoch is a `MergeEntry` (header, strength, block weights). The comparison asks "how does the
LoRA change from epoch to epoch?", so every epoch must be measured the same way: the strength
and the block weights must be the same for all of them (a different strength would look like
growth). The same file twice (the same path once resolved, links included) is refused: it is not
two epochs (two different files with the same epoch are `DuplicateEpoch`, decided from the
metadata). Whether the files really are epochs of one training (generation, modules, order) is
decided later, from the files (`core.compat_epochs_check`). The limit of 30 is the cost of the
run, which grows with the number of epochs, not with their pairs.

The base checkpoint is optional: with it each epoch is also measured against the weights it
changes. It must be of the generation of the epochs.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.compat_errors import InvalidEpochsRequest
from anima_merger.core.io import SafetensorsHeader, short_text
from anima_merger.core.lora_merge_request import MergeEntry
from anima_merger.core.weights import BlockWeights

MAX_EPOCHS: Final = 30
MIN_EPOCHS: Final = 2
_NEUTRAL: Final = 1.0


def _weights_key(weights: BlockWeights | None) -> BlockWeights | None:
    """The weights as they act: none, and weights that change nothing, are the same."""
    if weights is None or all(value == _NEUTRAL for _, value in weights.effective_values()):
        return None
    return weights


@dataclass(frozen=True)
class EpochsRequest:
    """The inputs of one epoch comparison; see the module text."""

    epochs: tuple[MergeEntry, ...]
    base: SafetensorsHeader | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "epochs", tuple(self.epochs))
        count = len(self.epochs)
        if count < MIN_EPOCHS:
            raise InvalidEpochsRequest(
                f"an epoch comparison compares epochs of one LoRA with each other and {count} "
                f"{'was' if count == 1 else 'were'} given. Add at least one more epoch "
                f"(a comparison takes {MIN_EPOCHS} to {MAX_EPOCHS})"
            )
        if count > MAX_EPOCHS:
            raise InvalidEpochsRequest(
                f"{count} epochs were given, but a comparison takes at most {MAX_EPOCHS}. "
                "Use fewer epochs (every second or third one is enough to see the trend)"
            )
        self._check_distinct_files()
        self._check_same_measure()
        if self.base is not None and not isinstance(self.base, SafetensorsHeader):
            raise InvalidEpochsRequest(
                "the base checkpoint must be a safetensors header read with read_header. "
                "Read the checkpoint file and pass its header, or leave the base out"
            )

    def _check_distinct_files(self) -> None:
        seen: dict[Path, str] = {}
        for item in self.epochs:
            name = short_text(item.header.path.name)
            resolved = item.header.path.resolve()
            if resolved in seen:
                raise InvalidEpochsRequest(
                    f"the same file was given twice: {seen[resolved]} and {name} are one file. "
                    "An epoch comparison needs different files: give each epoch once"
                )
            seen[resolved] = name

    def _check_same_measure(self) -> None:
        first, *rest = self.epochs
        for item in rest:
            if item.strength != first.strength:
                raise InvalidEpochsRequest(
                    "the epochs must have the same strength, otherwise a different strength "
                    f"looks like growth: {short_text(first.header.path.name)} has "
                    f"{first.strength} and {short_text(item.header.path.name)} has "
                    f"{item.strength}. Use one strength for every epoch"
                )
            if _weights_key(item.weights) != _weights_key(first.weights):
                raise InvalidEpochsRequest(
                    "the epochs must have the same block weights, otherwise they would not be "
                    f"measured the same way: {short_text(first.header.path.name)} and "
                    f"{short_text(item.header.path.name)} differ. Use the same block weights "
                    "for every epoch, or none"
                )
