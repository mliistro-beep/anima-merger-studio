"""Typed errors of the LoRA delta (the update a LoRA module makes to a checkpoint weight).

Every message says what is wrong and what the user can do about it.
"""

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.lora_format.errors import LoraFormatError

FLOAT32_ADVICE = (
    "The values go beyond float32 (3.4e38), usually because of a very large strength or block "
    "weight: use a smaller one. Only if they are already reasonable is the file probably "
    "damaged: save or download it again"
)
DAMAGED_ADVICE = "The file is damaged or is not a plain LoRA. Save or download it again"


class LoraDeltaError(AnimaMergerError):
    """Base of the errors raised when the update of a LoRA module cannot be computed."""


class InvalidLoraFactors(LoraDeltaError, LoraFormatError):
    """The down/up matrices of a module are not matrices, or their ranks differ."""


class InvalidDeltaValue(LoraDeltaError):
    """A strength, weight or scale that is not a usable number, or an update too large."""


class LoraTargetMismatch(LoraDeltaError):
    """A LoRA module that does not fit the checkpoint it is meant for (key or shape)."""


class LoraGenerationMismatch(LoraTargetMismatch):
    """A LoRA made for another generation of Anima than the checkpoint (block counts differ)."""


class LoraFileMismatch(LoraDeltaError):
    """A header, reader or parsed LoRA that do not belong to the same file."""
