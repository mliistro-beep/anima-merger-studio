"""Display levels: a value is turned into a small whole number, the same for the colours and for
the characters, so both show the same picture.

Single mode (a sequential scale from 0 to the largest value): levels 0 to `LEVELS - 1`; only an
exact 0 is level 0, so a small positive value is never shown as nothing. Comparison mode (a
diverging scale around 0, symmetric): levels -`DIVERGING_STEPS` to `DIVERGING_STEPS`, positive
for the first side, negative for the second, 0 only for an exact 0.
"""

import math
from collections.abc import Iterable
from typing import Final

LEVELS: Final = 8
DIVERGING_STEPS: Final = 4


def single_level(value: float, maximum: float) -> int:
    """The level of a value of 0 or more on a scale from 0 to `maximum` (above 0 when the value
    is)."""
    if value == 0:
        return 0
    return min(LEVELS - 1, max(1, math.ceil(value / maximum * (LEVELS - 1))))


def diverging_level(value: float, maximum: float) -> int:
    """The signed level of a value on a scale from -`maximum` to `maximum`."""
    if value == 0:
        return 0
    steps = min(DIVERGING_STEPS, max(1, math.ceil(abs(value) / maximum * DIVERGING_STEPS)))
    return steps if value > 0 else -steps


def largest(values: Iterable[float | None], *, signed: bool) -> float | None:
    """The largest value (the largest size when `signed`); None when there is no value."""
    sizes = [abs(v) if signed else v for v in values if v is not None]
    return max(sizes, default=None)
