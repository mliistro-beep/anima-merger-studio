"""The cosine range and the ratio k of the cosine methods (plain numbers, no tensors).

The cosine methods work in two passes over the model. The first pass computes the similarity of
each tensor of A and B (`core.methods.tensor_similarity`). `cosine_range` then takes all the
similarities and finds the range the model really uses (the lowest and highest 1% are dropped by
sorted position, so one odd tensor does not stretch it; with fewer than 100 values nothing is
dropped). The second pass turns each similarity into a ratio k between 0 and 1 with
`cosine_ratio`: the most similar tensors get k = 0 and the most different ones k = 1.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from anima_merger.core.methods_errors import (
    EmptySimilarities,
    InvalidTrim,
    NonFiniteResult,
    non_finite_message,
)

DEFAULT_TRIM = 0.01


@dataclass(frozen=True)
class CosineRange:
    """The lowest and highest similarity of a model, after the trim."""

    low: float
    high: float


def _finite(value: float, what: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise NonFiniteResult(non_finite_message(what))
    return number


def cosine_range(similarities: Iterable[float], trim: float = DEFAULT_TRIM) -> CosineRange:
    """Min and max of the similarities after dropping `trim` of them at each end.

    The count dropped at each end is `floor(n * trim)` of the sorted values, so with the default
    1% a model with 300 tensors drops 3 at each end, and one with fewer than 100 drops none.
    At least one value always stays. `trim` must be in [0, 0.5). An empty input raises
    `EmptySimilarities`.
    """
    if not 0.0 <= trim < 0.5:  # also false for NaN
        raise InvalidTrim(f"trim is {trim}, but it must be from 0 up to (not including) 0.5.")
    values = sorted(_finite(value, "a similarity") for value in similarities)
    if not values:
        raise EmptySimilarities(
            "there are no similarity values, so no range can be computed. Run the first pass "
            "over at least one tensor."
        )
    # The trim as typed (its shortest decimal form), so 0.29 of 100 values is exactly 29; at least
    # one value always stays.
    drop = min(math.floor(len(values) * Fraction(repr(trim))), (len(values) - 1) // 2)
    kept = values[drop : len(values) - drop]
    return CosineRange(low=kept[0], high=kept[-1])


def cosine_ratio(similarity: float, similarity_range: CosineRange) -> float:
    """The ratio k in [0, 1]: 0 for the most similar tensors, 1 for the most different.

    A similarity at or above the top of the range gives 0 (the tensor of A is kept), one below
    the bottom gives 1, and in between `k = (max - s) / (max - min)`. The clamp goes by
    direction, so a tensor outside the trimmed range is never mistaken for a typical one, also
    when the trim collapses the range to one point (max == min): then equal tensors keep A and
    any less similar tensor takes B. k is continuous as the range narrows to zero width.
    """
    value = _finite(similarity, "the similarity")
    high, low = similarity_range.high, similarity_range.low
    if value >= high:
        return 0.0
    if value < low:
        return 1.0
    return (high - value) / (high - low)
