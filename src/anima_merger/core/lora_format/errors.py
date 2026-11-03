"""Typed errors of the LoRA file parser.

Every message names the file (escaped with repr, like core/io.py), says what is wrong and what
the user can do about it. Keys and values read from the file are shortened before they are
echoed, so a message stays small whatever the file contains. The helpers that build messages
are in core/messages.py.
"""

from anima_merger.core.errors import AnimaMergerError


class LoraFormatError(AnimaMergerError):
    """Base of the errors raised when a file is not a plain LoRA this version can read."""


class LoraKeyMismatch(LoraFormatError):
    """Keys that map to no module of the Anima profile, or have an unknown prefix or suffix."""


class MixedLoraFormats(LoraFormatError):
    """Keys of the kohya and the PEFT format in the same file."""


class IncompleteLoraModule(LoraFormatError):
    """A module with only one half of its down/up pair (an alpha tensor alone counts)."""


class LoraShapeMismatch(LoraFormatError):
    """Ranks that differ, shapes that are not plain matrices, or sizes that do not fit Anima."""


class LoraBlockOutOfRange(LoraFormatError):
    """The LoRA has modules in blocks beyond the ones of the Anima generation in use."""

    def __init__(self, message: str, highest_block: int) -> None:
        super().__init__(message)
        self.highest_block = highest_block  # the largest block index found past the profile


class UnsupportedLoraType(LoraFormatError):
    """A LoRA variant that is not a plain low-rank pair (LoHa, LoKr, DoRA, OFT, full diffs)."""


class InvalidLoraAlpha(LoraFormatError):
    """An alpha tensor that is negative, too large, not a finite number, or cannot be read."""


class LoraNotConvertible(LoraFormatError):
    """A LoRA that cannot be converted to the other format (the message says why and what to do)."""
