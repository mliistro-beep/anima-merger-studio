"""Typed errors of merging LoRAs into one LoRA. Every message says what to do."""

from anima_merger.core.errors import AnimaMergerError


class LoraMergeError(AnimaMergerError):
    """Base of the errors raised when a LoRA merge cannot be set up."""


class InvalidLoraMergeRequest(LoraMergeError):
    """The request is not valid (a strength, the number of LoRAs, the rank, an option)."""


class LoraNotMergeable(LoraMergeError):
    """A file given as a LoRA is not an Anima LoRA this version can merge."""


class LoraSizesDiffer(LoraMergeError):
    """The same module has other sizes in two LoRAs: they were made for different models."""


class RankTooLarge(LoraMergeError):
    """The rank of a merged module would be above what a LoRA file may hold."""


class NothingToMerge(LoraMergeError):
    """No module is left to write: every one has weight 0 or the options leave it out."""


class FormatCannotHoldTextEncoder(LoraMergeError):
    """The PEFT format has no text encoder part but the merged LoRA would have one."""


class UnsupportedStoredType(LoraMergeError):
    """The factors of the first LoRA are stored in a type the merge cannot write back."""


class MetadataTooLarge(LoraMergeError):
    """The metadata asked for would not fit the header of a safetensors file."""
