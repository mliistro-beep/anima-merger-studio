"""Typed errors of the LoRA compatibility check. Every message says what to do.

Problems found INSIDE a readable LoRA (a tensor with NaN, factors too large to measure) are
results of the check, not errors; these are for a request or a base checkpoint that cannot be
used at all.
"""

from anima_merger.core.errors import AnimaMergerError


class CompatError(AnimaMergerError):
    """Base of the errors raised when a compatibility check cannot be set up."""


class InvalidCompatRequest(CompatError):
    """The request is not valid: the number of LoRAs, or the base checkpoint given."""


class BaseCheckpointMismatch(CompatError):
    """The base checkpoint is not of the generation of the LoRAs, or its tensors have other
    shapes than the LoRA modules change."""
