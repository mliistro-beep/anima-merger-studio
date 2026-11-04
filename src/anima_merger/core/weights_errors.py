"""Typed errors of the block weights.

Every message says what is wrong and what the user can do about it. Text that comes from the
user (a name, a number) is shortened before it is echoed.
"""

from anima_merger.core.errors import AnimaMergerError


class WeightsError(AnimaMergerError):
    """Base of the errors raised when weights are not valid or do not fit a model."""


class InvalidWeightValue(WeightsError):
    """A weight that is not a number, not finite, or beyond the limit (nearly always a typo)."""


class InvalidWeightRange(WeightsError):
    """A range of blocks that is reversed, outside the model, or overlaps another range."""


class UnknownWeightName(WeightsError):
    """A block, group, component, tensor or preset that the model does not have (or a repeat)."""


class BlockCountMismatch(WeightsError):
    """Weights made for a model with another number of blocks."""


class WeightsTextError(WeightsError):
    """A compact weights string that cannot be read."""
