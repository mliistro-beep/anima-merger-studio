"""Typed errors of the conflict fix between two LoRAs. Every message says what to do.

Problems found INSIDE a readable LoRA (a tensor with NaN, factors too large to measure) are
results of the fix (`LoraFixReport.problems`), not errors: the module is copied. These are for a
request that cannot be run at all, and for a fix that would write damaged values (a result the
fix itself made: `FixResultDamaged`) or that the computer could not compute (`FixMathFailed`,
`FixOutOfMemory`): nothing is written then. The errors of recognizing the LoRAs are those of the
LoRA merge (`LoraNotMergeable`, the `LoraFormatError` subclasses), of the module sizes
`LoraSizesDiffer`, of the destination `SafeWriteError`.
"""

from anima_merger.core.errors import AnimaMergerError


class CompatFixError(AnimaMergerError):
    """Base of the errors raised when a conflict fix cannot be set up."""


class InvalidCompatFixRequest(CompatFixError):
    """The request is not valid: the amount, the directions, the blocks or the files given."""


class FixSameFile(InvalidCompatFixRequest):
    """The reference and the LoRA to fix are the same file."""


class FixGenerationsDiffer(CompatFixError):
    """The two LoRAs were made for different generations of Anima: this fix does not remap."""


class FixBlocksOutOfRange(CompatFixError):
    """A block number given does not exist in the generation of the LoRAs."""


class NothingToCorrect(CompatFixError):
    """No module of the LoRA to fix could be corrected: no module in common, or none in the
    blocks chosen."""


class FixRankTooLarge(CompatFixError):
    """A module of one of the LoRAs has a rank the fix does not accept (`MAX_FIX_RANK`)."""


class FixResultDamaged(CompatFixError):
    """The fix would write NaN, infinite or too large values: nothing is written."""


class FixMathFailed(CompatFixError):
    """The numerical computation of a module failed (a failure of the linear algebra)."""


class FixOutOfMemory(CompatFixError):
    """The computer ran out of memory while computing a module."""
