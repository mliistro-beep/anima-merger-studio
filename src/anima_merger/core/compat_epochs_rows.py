"""The row of each epoch from the sums over the DiT (no torch): see `core.compat_epochs_types`.

Movement, growth and the cosines need the energy of the epoch they compare with; when it is 0
(the LoRA has no update at all there) the measure is None, never a division by zero. The strength
equivalence is only given when the direction of the epoch is that of the final epoch (cosine at
least `STABLE_DIRECTION_COSINE`), because "the final epoch at this strength" is not a fair way to
say it for another direction.

The growth is in one unit for the whole report: "per 1000 steps" only when every epoch has a step
count and the counts strictly increase in the order used, else "per epoch" for every row (a unit
that changed from row to row could not be compared).
"""

import math
from collections.abc import Sequence

from anima_merger.core.compat_epochs_meta import EpochMeta
from anima_merger.core.compat_epochs_sums import Sums
from anima_merger.core.compat_epochs_thresholds import STABLE_DIRECTION_COSINE
from anima_merger.core.compat_epochs_types import (
    GROWTH_PER_1000_STEPS,
    GROWTH_PER_EPOCH,
    EpochRow,
)

STEPS_PER_UNIT = 1000


def _cosine(dot: float, a: float, b: float) -> float | None:
    if a <= 0.0 or b <= 0.0:
        return None
    return min(max(dot / (math.sqrt(a) * math.sqrt(b)), -1.0), 1.0)


def _rising_steps(metas: Sequence[EpochMeta]) -> tuple[int, ...] | None:
    """The step counts when every epoch has one and they strictly increase, else None."""
    steps = tuple(m.steps for m in metas if m.steps is not None)
    if len(steps) != len(metas) or any(b <= a for a, b in zip(steps, steps[1:], strict=False)):
        return None
    return steps


def _growth(sums: Sums, steps: Sequence[int] | None, k: int) -> tuple[float | None, str | None]:
    before, now = sums.energy[k - 1], sums.energy[k]
    if before <= 0.0:
        return None, None
    change = math.sqrt(now) / math.sqrt(before) - 1.0
    if steps is None:
        return change, GROWTH_PER_EPOCH
    return change / (steps[k] - steps[k - 1]) * STEPS_PER_UNIT, GROWTH_PER_1000_STEPS


def _movement(sums: Sums, k: int) -> float | None:
    before = sums.energy[k - 1]
    if before <= 0.0:
        return None
    gap = sums.energy[k] + before - 2.0 * sums.previous[k]
    return math.sqrt(max(gap, 0.0) / before)


def epoch_rows(
    metas: Sequence[EpochMeta],
    sums: Sums,
    text_energy: Sequence[float],
    relative: Sequence[float | None],
) -> tuple[EpochRow, ...]:
    """One row per epoch; `metas` are in epoch order."""
    final = sums.energy[-1]
    steps = _rising_steps(metas)
    rows = []
    for k, meta in enumerate(metas):
        growth, unit = _growth(sums, steps, k) if k else (None, None)
        to_final = _cosine(sums.final[k], sums.energy[k], final)
        stable = to_final is not None and to_final >= STABLE_DIRECTION_COSINE
        rows.append(
            EpochRow(
                position=k,
                name=meta.name,
                epoch=meta.epoch,
                steps=meta.steps,
                norm=math.sqrt(sums.energy[k]),
                text_encoder_norm=math.sqrt(text_energy[k]),
                growth=growth,
                growth_unit=unit,
                movement=_movement(sums, k) if k else None,
                cosine_previous=(
                    _cosine(sums.previous[k], sums.energy[k], sums.energy[k - 1]) if k else None
                ),
                cosine_final=to_final,
                strength_equivalent_final=sums.final[k] / final if stable else None,
                relative_to_base=relative[k],
            )
        )
    return tuple(rows)
