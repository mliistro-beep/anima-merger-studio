"""What a bake returns: the file, the warnings, the recipe, the counts and the rounding loss."""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.lora_apply_rounding import RoundingStats
from anima_merger.core.lora_delta_index import TextEncoderLeftOut
from anima_merger.core.recipe_bake import BakeRecipe
from anima_merger.core.safety_types import Finding, messages


@dataclass(frozen=True)
class BakeStats:
    """What happened to the tensors of the checkpoint: counts of tensors, not of values.

    `changed` got an update from at least one LoRA module; `copied` did not (the stored bytes,
    or re-encoded when a precision was chosen). `reencoded` is how many were written in another
    type than the stored one (it overlaps with the other two). `skipped_weight_zero` counts the
    LoRA modules not applied because their effective weight is 0 (their factors were never read)
    and `skipped_copy_weights` those the block weights say to copy.
    """

    changed: int
    copied: int
    reencoded: int
    skipped_weight_zero: int
    skipped_copy_weights: int


@dataclass(frozen=True)
class BakeResult:
    """The file written, what the user has to be told, the recipe stored in it, and the counts.

    `rounding` is the part of the update lost by rounding to the output type (see
    `core.lora_apply_rounding`). `text_encoder_left_out` lists the text encoder modules of the
    LoRAs that were not applied (a checkpoint holds only the DiT).
    """

    path: Path
    findings: tuple[Finding, ...]
    recipe: BakeRecipe
    stats: BakeStats
    rounding: RoundingStats
    text_encoder_left_out: tuple[TextEncoderLeftOut, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """The messages of the findings, as the CLI prints them."""
        return messages(self.findings)
