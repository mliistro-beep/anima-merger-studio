"""The traffic light of the compatibility check: thresholds, lights and the words of a verdict.

The measures are certain (they are computed on the weights). The thresholds below are NOT: they
are a first calibration on LoRAs of Anima (to verify on Anima, to be recalibrated in M3 with
generated images), and what a light means for the images is a risk, not a proven effect.

A measure lights a pair only where it matters: in a block where both LoRAs have a real share of
their energy (`significant`), and for the whole DiT. A block where one of them hardly changes
anything cannot be a conflict. The share needed is half of the even share of a block
(`SIGNIFICANT_SHARE_OF_EVEN` / blocks: 1.8% of the DiT energy at 28 blocks, 0.96% at 52): an
absolute 2% would leave out half of the blocks of the larger generations.

The cosine is judged by its size (a strongly negative value means the LoRAs cancel each other,
a strongly positive one that they add up twice); the overlap and the total strength are judged
as they are. A low cosine does NOT mean the LoRAs are of different concepts: two LoRAs of the
same subject, trained on different images, had a cosine of 0.08.
"""

import math
from collections.abc import Sequence
from typing import Final

from anima_merger.core.compat_types import LIGHT_ORDER, Light, Reason, worst_light

COSINE_YELLOW_FROM: Final = 0.2
COSINE_RED_ABOVE: Final = 0.5
OVERLAP_YELLOW_FROM: Final = 0.3
OVERLAP_RED_ABOVE: Final = 0.6
STRENGTH_YELLOW_FROM: Final = 1.5
STRENGTH_RED_ABOVE: Final = 2.5
SIGNIFICANT_SHARE_OF_EVEN: Final = 0.5
# The conflict fix is not offered for a pair whose total cosine is above this. First calibration,
# to verify on Anima: two epochs of one training measured 0.97 and two different LoRAs 0.08;
# above it almost nothing of the fixed LoRA would remain.
FIX_MAX_COSINE: Final = 0.5

CERTAINTY_TEXT: Final = (
    "The measures are certain (they are computed on the weights); what the light means for the "
    "images is to verify on Anima, and the thresholds are a first calibration. A low cosine does "
    "not mean the LoRAs are of different concepts: two LoRAs of the same subject measured 0.08"
)

_CAUSES: Final = {
    "cosine+": "they change the same weights in the same direction, so their effects add up "
    "twice (saturated colors, burnt strokes are possible)",
    "cosine-": "they change the same weights in opposite directions, so they may cancel each "
    "other (one LoRA fades, or artifacts appear)",
    "overlap": "they use the same weight directions, so one of them may dominate and the "
    "subject or the style may deform",
    "strength": "the sum of the two is much larger than the strongest alone, so the images may "
    "be spoiled even by compatible LoRAs",
}


def _level(value: float, yellow_from: float, red_above: float) -> Light:
    if value > red_above:
        return Light.RED
    return Light.YELLOW if value >= yellow_from else Light.GREEN


def cosine_light(value: float | None) -> Light | None:
    if value is None:
        return None
    return _level(abs(value), COSINE_YELLOW_FROM, COSINE_RED_ABOVE)


def overlap_light(value: float | None) -> Light | None:
    return None if value is None else _level(value, OVERLAP_YELLOW_FROM, OVERLAP_RED_ABOVE)


def strength_light(value: float | None, factor: float = 1.0) -> Light | None:
    """The light of a total strength ratio; `factor` scales the limits (see `sum_factor`)."""
    if value is None:
        return None
    return _level(value, STRENGTH_YELLOW_FROM * factor, STRENGTH_RED_ABOVE * factor)


def sum_factor(count: int) -> float:
    """The factor of the strength limits for the sum of `count` LoRAs: 1 for a pair, and
    sqrt(count / 2) from three on, because the sum of `count` orthogonal LoRAs of the same size
    is sqrt(count) times the strongest and must not light just for being many (to verify on
    Anima)."""
    return math.sqrt(count / 2) if count >= 3 else 1.0


def adjusted_overlap(overlap: float | None, chance: float | None) -> float | None:
    """The overlap above chance, (overlap - chance) / (1 - chance), between 0 and 1."""
    if overlap is None or chance is None:
        return None
    if chance >= 1.0:
        return 0.0
    return min(max((overlap - chance) / (1.0 - chance), 0.0), 1.0)


def is_significant(shares: Sequence[float], blocks: int) -> bool:
    """True when every share is at least half of the even share of a block."""
    return all(share >= SIGNIFICANT_SHARE_OF_EVEN / blocks for share in shares)


def _severity(measure: str, value: float) -> float:
    return abs(value) if measure == "cosine" else value


def _cause(measure: str, value: float) -> str:
    if measure == "cosine":
        return _CAUSES["cosine+" if value > 0 else "cosine-"]
    return _CAUSES[measure]


def reason_for(
    pair: tuple[int, int] | None,
    measure: str,
    total: tuple[float | None, Light | None],
    blocks: Sequence[tuple[int, float, Light]],
    names: str,
) -> Reason | None:
    """The reason a measure lights the pair (or the sum), or None when it stays green.

    `total` is the value and light of the whole DiT, `blocks` those of the significant blocks.
    The worst light wins; the blocks listed are the ones that have it; the value is the most
    extreme one among the places that have it.
    """
    places: list[tuple[int | None, float, Light]] = [
        (None, value, light) for value, light in [total] if value is not None and light is not None
    ]
    places += [(block, value, light) for block, value, light in blocks]
    worst = worst_light([light for _, _, light in places])
    if worst is Light.GREEN:
        return None
    lit = [(block, value) for block, value, light in places if light is worst]
    value = max((v for _, v in lit), key=lambda v: _severity(measure, v))
    listed = tuple(block for block, _ in lit if block is not None)
    where = f" in blocks {_ranges(listed)}" if listed else " over the whole model"
    text = (
        f"{names}: {measure} {value:+.2f}{where} ({worst.value}): {_cause(measure, value)}. "
        "The measure is certain; the effect on the images is to verify on Anima."
    )
    return Reason(pair, measure, worst, value, listed, text)


def _ranges(blocks: Sequence[int]) -> str:
    """Block numbers as text with runs joined: 14-18, 21."""
    runs: list[list[int]] = []
    for block in sorted(blocks):
        if runs and block == runs[-1][1] + 1:
            runs[-1][1] = block
        else:
            runs.append([block, block])
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in runs)


def block_ranges(blocks: Sequence[int]) -> str:
    """The text of a list of blocks with runs joined (shared with the suggestions)."""
    return _ranges(blocks)


def verdict_text(light: Light, reasons: Sequence[Reason], names: str) -> str:
    """The sentence of a pair or of the sum, always followed by the certainty text."""
    if light is Light.GREEN:
        head = f"{names}: no sign of conflict was measured"
    else:
        worst = max(reasons, key=lambda r: LIGHT_ORDER[r.light])
        head = f"{names}: {light.value} light, mainly because of the {worst.measure}"
    return f"{head}. {CERTAINTY_TEXT}."
