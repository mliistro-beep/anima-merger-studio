"""Neutral presets, a linear ramp and seeded random weights for the blocks of a profile.

Presets are data: a curve of (position, value) points, with position 0 for the first main block
and 1 for the last, so they scale with the block count (28, 40 and 52 blocks alike). Between two
points the value is linear; two points at the same position make a step (the value of the later
one applies from that position on). Names and descriptions only talk about position: what the
blocks of Anima do is not verified (see DOCS/anima-format.md), so no preset claims a meaning.

A preset sets every slider of `profile.block_order`. The groups listed before the first main
block (x_embedder, t_embedder, llm_adapter) take the value of position 0 and the ones after the
last block (final_layer) the value of position 1.

`random_weights` is reproducible on purpose: `random.Random(seed)` (never the global generator)
draws one `random()` per slider in the order of `profile.block_order`, and each draw d gives
`round(low + (high - low) * d, 3)`, held inside the bounds. The generator of CPython is a
Mersenne Twister whose `random()` stream for an integer seed does not change between versions, so
the same seed, profile and bounds always give the same values.

Like the presets, it sets llm_adapter independently of the cross-attention: whether the two
should be tied is an open hypothesis (to verify on Anima, see DOCS/anima-format.md).
"""

import random
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from types import MappingProxyType
from typing import Final

from anima_merger.core.arch import ArchProfile
from anima_merger.core.io import short_text
from anima_merger.core.weights import BlockWeights, block_groups, check_value
from anima_merger.core.weights_errors import InvalidWeightValue, UnknownWeightName

Curve = tuple[tuple[float, float], ...]
_THIRD: Final = 1 / 3
_TWO_THIRDS: Final = 2 / 3
_DIGITS: Final = 3
_POSITION_ONLY = (
    "Only the position of the block is used: what the blocks do on Anima is not verified."
)
_ADAPTER_NOTE = (
    " The llm_adapter group is set by position like the others, independently of the "
    "cross-attention (to verify on Anima: see the open hypothesis in DOCS/anima-format.md)."
)


@dataclass(frozen=True)
class Preset:
    """A named curve of weights over the position of the blocks."""

    name: str
    description: str
    points: Curve  # (position 0-1, value 0-1), sorted by position


def _preset(name: str, description: str, points: Curve) -> tuple[str, Preset]:
    return name, Preset(name, description, points)


PRESETS: Final[Mapping[str, Preset]] = MappingProxyType(
    dict(
        [
            _preset(
                "flat",
                "The same value everywhere: it does not depend on the position of the block.",
                ((0.0, 1.0), (1.0, 1.0)),
            ),
            _preset(
                "initial_blocks",
                "High on the first third of the blocks by position, low on the rest. "
                + _POSITION_ONLY
                + _ADAPTER_NOTE,
                ((0.0, 1.0), (_THIRD, 1.0), (_THIRD, 0.0), (1.0, 0.0)),
            ),
            _preset(
                "central_blocks",
                "High on the middle third of the blocks by position, low on the rest. "
                + _POSITION_ONLY
                + _ADAPTER_NOTE,
                (
                    (0.0, 0.0),
                    (_THIRD, 0.0),
                    (_THIRD, 1.0),
                    (_TWO_THIRDS, 1.0),
                    (_TWO_THIRDS, 0.0),
                    (1.0, 0.0),
                ),
            ),
            _preset(
                "final_blocks",
                "High on the last third of the blocks by position, low on the rest. "
                + _POSITION_ONLY
                + _ADAPTER_NOTE,
                ((0.0, 0.0), (_TWO_THIRDS, 0.0), (_TWO_THIRDS, 1.0), (1.0, 1.0)),
            ),
            _preset(
                "ramp_up",
                "Rises in a straight line from low at the first block to high at the last. "
                + _POSITION_ONLY
                + _ADAPTER_NOTE,
                ((0.0, 0.0), (1.0, 1.0)),
            ),
            _preset(
                "ramp_down",
                "Falls in a straight line from high at the first block to low at the last. "
                + _POSITION_ONLY
                + _ADAPTER_NOTE,
                ((0.0, 1.0), (1.0, 0.0)),
            ),
        ]
    )
)


def _curve_value(points: Curve, position: float) -> float:
    for (x0, v0), (x1, v1) in pairwise(points):
        if x0 <= position < x1:
            return v0 + (v1 - v0) * (position - x0) / (x1 - x0)
    return points[-1][1]


def _mix(low: float, high: float, fraction: float) -> float:
    """`low` at fraction 0 and `high` at fraction 1, exactly, and a straight line between."""
    return low * (1.0 - fraction) + high * fraction


def _positions(profile: ArchProfile) -> dict[str, float]:
    """The position 0-1 of every slider: extras before the blocks are 0, after them 1."""
    blocks = block_groups(profile)
    last = max(len(blocks) - 1, 1)
    first_block = next(i for i, name in enumerate(profile.block_order) if name in blocks)
    result: dict[str, float] = {}
    for index, name in enumerate(profile.block_order):
        if name in blocks:
            result[name] = blocks[name] / last
        else:
            result[name] = 0.0 if index < first_block else 1.0
    return result


def curve_weights(profile: ArchProfile, points: Curve, low: float, high: float) -> BlockWeights:
    """Weights that follow a curve between `low` (curve value 0) and `high` (curve value 1)."""
    low = check_value(low, "the lower value")
    high = check_value(high, "the upper value")
    positions = _positions(profile)
    values = tuple(
        (name, _mix(low, high, _curve_value(points, position)))
        for name, position in positions.items()
    )
    return BlockWeights(profile, blocks=values)


def _ordered_bounds(low: float, high: float, hint: str = "") -> tuple[float, float]:
    """The bounds, checked as weights, with the lower one not above the upper one."""
    low = check_value(low, "the lower bound")
    high = check_value(high, "the upper bound")
    if low > high:
        raise InvalidWeightValue(
            f"the lower bound {low:g} is above the upper bound {high:g}. "
            f"Use a lower bound that is not above the upper bound{hint}"
        )
    return low, high


def preset_weights(
    profile: ArchProfile, name: str, *, low: float = 0.0, high: float = 1.0
) -> BlockWeights:
    """The weights of a preset; `low` and `high` give the values of its curve 0 and 1.

    `low` above `high` is refused, as for `random_weights`: a preset that falls already exists
    (`ramp_down`), and swapped bounds are nearly always a typo. `interpolate` is not affected:
    its `start` and `end` may be in any order.
    """
    preset = PRESETS.get(name)
    if preset is None:
        raise UnknownWeightName(
            f"{short_text(name)} is not a preset: the presets are {', '.join(PRESETS)}. "
            "Choose one of them"
        )
    low, high = _ordered_bounds(
        low, high, " (for a shape that falls, use a preset that falls, such as ramp_down)"
    )
    return curve_weights(profile, preset.points, low, high)


def interpolate(profile: ArchProfile, start: float, end: float) -> BlockWeights:
    """A straight line along the blocks, from `start` at the first block to `end` at the last."""
    return curve_weights(profile, ((0.0, 0.0), (1.0, 1.0)), start, end)


def random_weights(
    profile: ArchProfile, seed: int, *, low: float = 0.0, high: float = 1.0
) -> BlockWeights:
    """Reproducible random weights inside [low, high]; the algorithm is in the module text."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise InvalidWeightValue(
            f"the seed is {short_text(seed)}, which is not a whole number. "
            "Use a whole number such as 42"
        )
    if seed < 0:
        raise InvalidWeightValue(
            f"the seed is {seed}: a negative seed gives the same values as {-seed}, so two "
            "seeds would look different and not be. Use a whole number of 0 or more"
        )
    low, high = _ordered_bounds(low, high)
    # Reproducible exploration, not security.
    rng = random.Random(seed)  # nosec B311
    values = tuple(
        (name, min(max(round(low + (high - low) * rng.random(), _DIGITS), low), high))
        for name in profile.block_order
    )
    return BlockWeights(profile, blocks=values)
