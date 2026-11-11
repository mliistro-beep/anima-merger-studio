"""The rule that sets the rank of a module when a LoRA is reduced by SVD (svd merge, resize).

A `RankRule` has a `method`, a `param` and a `max_rank`:

- `fixed`: every module gets `max_rank` (no parameter), or less when the module cannot hold that;
- `sv_ratio`: keep the singular values larger than the first one divided by `param` (above 1);
- `sv_cumulative`: keep the fewest values whose sum reaches the share `param` (above 0, up to 1)
  of the sum of all of them;
- `sv_fro`: the same on the Frobenius norm: the squares of the kept values reach `param ** 2` of
  the sum of all the squares (so `param` is the share of the norm of the update that is kept,
  above 0, up to 1);
- `sv_knee`: the knee of the curve of the cumulative energy, found with the Kneedle method;
  `param` is a multiplier (above 0) of the knee: the rank is `round(param * knee)`, so 1 is the
  standard knee, 0.5 half of it and 2 twice. This is a heuristic: it adapts to the shape of each
  module, but it does not promise any quality of the images.

Whatever the method, the rank of a module is at most `max_rank`, at most the number of singular
values, at most what the module can hold, and at least 1. A module whose largest singular value is
at or under `ZERO_SINGULAR_VALUE` (1e-6, the limit of the sd-scripts) has no update to keep: its
rank is 1 and the module is kept. The limit is absolute and not relative to the other modules, as
in the reference, because the singular values here are those of the update itself, strength
included: an update whose largest value is under 1e-6 is far under the rounding of the weights
it changes. The `fixed` rule looks at no value, so a plan with it can be made from headers alone.

How well each rule works on Anima (which parameter keeps the images) is to verify; the ranks they
give are certain, they follow from the weights.

The `fixed` rule looks at no value, even on a module with no update: that module gets the rank
asked for (zeros, but the size announced), while a dynamic rule gives it rank 1. The share-based
rules (`sv_cumulative`, `sv_fro`) use float64 and `bisect_left` here, where sd-scripts uses a
float32 `cumsum` and `searchsorted`: the formula is the same, and the rank can differ by one only
when a share falls exactly on the target. The functions are pure and take plain floats, so this
module imports no torch.
"""

import math
from bisect import bisect_left
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from itertools import accumulate
from typing import Final

from anima_merger.core.io import short_text
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest

ZERO_SINGULAR_VALUE: Final = 1e-6
_KNEE_EPSILON: Final = 1e-10  # the same guard as the reference against a flat curve


class RankMethod(StrEnum):
    """How the rank of a module is chosen."""

    FIXED = "fixed"
    SV_RATIO = "sv_ratio"
    SV_CUMULATIVE = "sv_cumulative"
    SV_FRO = "sv_fro"
    SV_KNEE = "sv_knee"


# method -> (what the parameter must be, test)
_RANGES: Final[dict[RankMethod, tuple[str, Callable[[float], bool]]]] = {
    RankMethod.SV_RATIO: ("above 1", lambda p: p > 1.0),
    RankMethod.SV_CUMULATIVE: ("above 0 and at most 1", lambda p: 0.0 < p <= 1.0),
    RankMethod.SV_FRO: ("above 0 and at most 1", lambda p: 0.0 < p <= 1.0),
    RankMethod.SV_KNEE: ("above 0", lambda p: p > 0.0),
}


@dataclass(frozen=True)
class RankRule:
    """A rule for the rank of every module; see the module text. Checked when it is made."""

    method: RankMethod
    param: float | None
    max_rank: int

    def __post_init__(self) -> None:
        method = _method(self.method)
        object.__setattr__(self, "method", method)
        max_rank = self.max_rank
        if isinstance(max_rank, bool) or not isinstance(max_rank, int):
            raise InvalidLoraMergeRequest(
                f"the maximum rank must be a whole number, not {short_text(max_rank)}. "
                f"Give a rank from 1 to {MAX_LORA_RANK}"
            )
        if not 1 <= max_rank <= MAX_LORA_RANK:
            raise InvalidLoraMergeRequest(
                f"the rank {max_rank} is outside what a LoRA can hold (1 to {MAX_LORA_RANK}). "
                "Choose a rank in that range"
            )
        if method is RankMethod.FIXED:
            if self.param is not None:
                raise InvalidLoraMergeRequest(
                    f"a fixed rank takes no parameter, and {short_text(self.param)} was given. "
                    "Remove the parameter, or choose a rank rule that uses one"
                )
            return
        object.__setattr__(self, "param", _checked_param(method, self.param))

    @property
    def is_dynamic(self) -> bool:
        """True when the rank of a module depends on its singular values."""
        return self.method is not RankMethod.FIXED

    def describe(self) -> str:
        """The rule in a few words, for messages and for the `recipe` command."""
        if not self.is_dynamic:
            return f"fixed rank {self.max_rank}"
        return f"{self.method.value} {self.param:g}, at most {self.max_rank} per module"


def _method(value: object) -> RankMethod:
    if isinstance(value, str):
        for method in RankMethod:
            if method.value == value:
                return method
    choices = ", ".join(method.value for method in RankMethod)
    raise InvalidLoraMergeRequest(
        f"the rank method {short_text(value)} is not known. Choose one of: {choices}"
    )


def _checked_param(method: RankMethod, param: object) -> float:
    if param is None:
        raise InvalidLoraMergeRequest(
            f"the rank method {method.value} needs a parameter and none was given. "
            f"Give a number ({_RANGES[method][0]})"
        )
    if isinstance(param, bool) or not isinstance(param, int | float) or not is_finite_number(param):
        raise InvalidLoraMergeRequest(
            f"the parameter of {method.value} must be a finite number, not "
            f"{short_text(param)}. Give a number ({_RANGES[method][0]})"
        )
    wanted, test = _RANGES[method]
    if not test(float(param)):
        raise InvalidLoraMergeRequest(
            f"the parameter of {method.value} must be {wanted}, not {param:g}. "
            f"Choose a number that is {wanted}"
        )
    return float(param)


def is_finite_number(number: float) -> bool:
    """True for a finite number; an integer beyond the range of a float is not finite."""
    try:
        return math.isfinite(float(number))
    except OverflowError:
        return False


def choose_rank(rule: RankRule, singular_values: Sequence[float], module_rank: int) -> int:
    """The rank of a module: `singular_values` are those of its update, in descending order, and
    `module_rank` is the most the module can hold (see the module text for the caps). The `fixed`
    rule looks at no value (a module with no update keeps the rank asked for)."""
    cap = max(1, min(rule.max_rank, len(singular_values), module_rank))
    if not rule.is_dynamic:
        return cap
    if not singular_values or singular_values[0] <= ZERO_SINGULAR_VALUE:
        return 1
    param = rule.param or 0.0  # a dynamic rule always has one
    return max(1, min(_RANK[rule.method](singular_values, param), cap))


def _rank_ratio(values: Sequence[float], target: float) -> int:
    """Number of values above `values[0] / target`.

    Formula from kohya-ss/sd-scripts, networks/resize_lora.py, `index_sv_ratio` (commit
    690ea7f9, Apache-2.0): the index is the count of the values strictly above
    the first over the target, minus 1, clamped to [0, n - 1]. Re-implemented over plain floats.
    """
    smallest = values[0] / target
    count = sum(1 for value in values if value > smallest)
    return max(1, min(count, len(values)))


def _first_share_reaching(weights: Sequence[float], target: float) -> int:
    """How many leading `weights` it takes for their cumulative share to reach `target`."""
    cumulative = list(accumulate(weights))
    shares = [value / cumulative[-1] for value in cumulative]
    return max(1, min(bisect_left(shares, target) + 1, len(weights)))


def _rank_cumulative(values: Sequence[float], target: float) -> int:
    """Rank where the cumulative sum of the values reaches the share `target`.

    Formula from kohya-ss/sd-scripts, networks/resize_lora.py, `index_sv_cumulative` (commit
    690ea7f9, Apache-2.0): a left search of the target in the cumulative sums divided by the total.
    """
    return _first_share_reaching(values, target)


def _rank_fro(values: Sequence[float], target: float) -> int:
    """Rank where the cumulative sum of the squares reaches `target ** 2` of the total.

    Formula from kohya-ss/sd-scripts, networks/resize_lora.py, `index_sv_fro` (commit
    690ea7f9, Apache-2.0): the same search on the squares, against the square of the target.
    """
    return _first_share_reaching([value * value for value in values], target * target)


def _rank_knee(values: Sequence[float], multiplier: float) -> int:
    """The knee of the cumulative energy times `multiplier`, rounded half up.

    Kneedle (Satopaa, Albrecht, Irwin and Raghavan, "Finding a 'Kneedle' in a Haystack: Detecting
    Knee Points in System Behavior", ICDCSW 2011) applied to the curve of the cumulative energy:
    with the values in descending order, E_k is the share of the sum of the squares held by the
    first k values and x_k = k / n; the knee is the first k that maximizes E_k - x_k, the point
    farthest above the diagonal. The method is applied here by this project; it is not taken from
    another program. It is a heuristic.
    """
    total = sum(value * value for value in values)
    count = len(values)
    best, knee, running = -1.0, 1, 0.0
    for place, value in enumerate(values, start=1):
        running += value * value
        distance = running / total - place / count
        if distance > best:
            best, knee = distance, place
    return math.floor(min(multiplier * knee, MAX_LORA_RANK) + 0.5)


_RANK: Final = {
    RankMethod.SV_RATIO: _rank_ratio,
    RankMethod.SV_CUMULATIVE: _rank_cumulative,
    RankMethod.SV_FRO: _rank_fro,
    RankMethod.SV_KNEE: _rank_knee,
}
