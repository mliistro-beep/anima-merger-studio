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


class InvalidEpochsRequest(CompatError):
    """The request of an epoch comparison is not valid: the number of epochs, or a strength or
    block weights that are not the same for every epoch."""


class EpochsNotComparable(CompatError):
    """The files are not epochs of one training: another generation, other trained modules."""


class DuplicateEpoch(EpochsNotComparable):
    """Two files have the same epoch (or the same step count): one is a copy, or they are not
    from the same training."""


class EpochFolderError(CompatError):
    """A folder given for an epoch comparison holds no epochs, or epochs of several trainings."""


class NoModulesMeasured(CompatError):
    """No module of the DiT could be measured in an epoch comparison: the files have none, or
    every module has a problem in some file (a diverged or damaged epoch)."""
