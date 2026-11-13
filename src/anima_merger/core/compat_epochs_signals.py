"""Signs of overcooking between the epochs of one LoRA (no torch).

The numbers they look at are measured on the weights (certain). That they mean the LoRA is
"overcooked" (too strong, burning the images) is a hypothesis: every signal is labelled to verify
on Anima, and the thresholds (`core.compat_epochs_thresholds`) are to be calibrated in M3 with
previews. Each signal names the epochs and the blocks involved:

- growth without a new direction: the norm grows faster than `GROWTH_LIMIT` between two
  consecutive epochs while the direction stays the same (the LoRA only gets stronger). In the
  first epochs a LoRA grows fast in one direction before it settles, which is not overcooking, so
  a step from epoch k-1 to k counts only when epoch k-1 is at or after the first epoch whose
  direction is already the final one (cosine with the final epoch at least
  `STABLE_DIRECTION_COSINE`); when that first epoch is the final one the signal cannot fire;
- concentrated growth: the share of a block in the total energy rises by `CONCENTRATION_FACTOR`
  or more from the first to the last epoch (advice: lower the weight of those blocks). The last
  share must be significant (`core.compat_verdict.is_significant`); the first share counts as at
  least the smallest significant share, so a block that had no update (or almost none) in the
  first epoch is judged against that floor: it is flagged without a ratio in the text, and the
  value of the signal is always a finite number.

The update over the base checkpoint is a number of the report (`EpochRow.relative_to_base`) and
no signal: nothing tells yet from which size it matters.
"""

from collections.abc import Sequence

from anima_merger.core.compat_epochs_thresholds import (
    CONCENTRATION_FACTOR,
    GROWTH_LIMIT,
    SAME_DIRECTION_COSINE,
    STABLE_DIRECTION_COSINE,
)
from anima_merger.core.compat_epochs_types import (
    GROWTH_PER_1000_STEPS,
    EpochBlockRow,
    EpochRow,
    EpochSignal,
)
from anima_merger.core.compat_verdict import (
    SIGNIFICANT_SHARE_OF_EVEN,
    block_ranges,
    is_significant,
)
from anima_merger.core.safety_types import Reliability

_SHOWN_NAMES = 3
VERIFY = "The numbers are measured; that this is overcooking is to verify on Anima."
_PER_1000_STEPS = "per 1000 steps (limit {limit:.0%})"
_PER_EPOCH = (
    "per epoch (the step counts are not known or do not increase, so the limit of {limit:.0%} "
    "treats an epoch as about 1000 steps)"
)


def _names(rows: Sequence[EpochRow], positions: Sequence[int]) -> str:
    shown = ", ".join(rows[p].name for p in positions[:_SHOWN_NAMES])
    more = len(positions) - _SHOWN_NAMES
    return shown if more <= 0 else f"{shown} and {more} more"


def _first_final_direction(rows: Sequence[EpochRow]) -> int | None:
    """The position of the first epoch whose direction is already the final one."""
    for row in rows:
        if row.cosine_final is not None and row.cosine_final >= STABLE_DIRECTION_COSINE:
            return row.position
    return None


def _growth_hits(rows: Sequence[EpochRow], first: int) -> list[tuple[EpochRow, float]]:
    """The epochs k whose step k-1 -> k grows above the limit in the same direction, k-1 being
    at or after `first`."""
    hits = []
    for row in rows[1:]:
        if row.position - 1 < first or row.growth is None or row.cosine_previous is None:
            continue
        if row.growth > GROWTH_LIMIT and row.cosine_previous >= SAME_DIRECTION_COSINE:
            hits.append((row, row.growth))
    return hits


def growth_signal(rows: Sequence[EpochRow]) -> EpochSignal | None:
    """Growth above the limit with the same direction after the direction is the final one;
    None when no epoch has it."""
    first = _first_final_direction(rows)
    if first is None:
        return None
    hits = _growth_hits(rows, first)
    if not hits:
        return None
    worst_row, worst = max(hits, key=lambda hit: hit[1])
    template = _PER_1000_STEPS if worst_row.growth_unit == GROWTH_PER_1000_STEPS else _PER_EPOCH
    positions = tuple(row.position for row, _ in hits)
    text = (
        f"The LoRA only gets stronger, without a new direction, at {_names(rows, positions)}: "
        f"the norm grows by up to {worst:.0%} {template.format(limit=GROWTH_LIMIT)} with the same "
        "direction as the epoch before. Later epochs may be overcooked: lower the strength or "
        f"use an earlier epoch. {VERIFY}"
    )
    return EpochSignal(
        "growth_without_direction", positions, (), worst, text, Reliability.TO_VERIFY
    )


def _rise(block: EpochBlockRow, k: int, floor: float) -> float:
    """The share of the block in epoch `k` over its first share, which counts as at least
    `floor` (so a share of zero or almost zero never gives an infinite or huge ratio)."""
    return block.shares[k] / max(block.shares[0], floor)


def _concentration_text(
    rows: Sequence[EpochRow],
    blocks: Sequence[EpochBlockRow],
    rises: dict[int, float],
    start: int,
    block_count: int,
) -> str:
    with_ratio = [
        b.block for b in blocks if b.block in rises and is_significant((b.shares[0],), block_count)
    ]
    from_nothing = sorted(set(rises) - set(with_ratio))
    first, last = rows[0].name, rows[-1].name
    parts = []
    if with_ratio:
        worst = max(rises[block] for block in with_ratio)
        listed = block_ranges(with_ratio)
        parts.append(
            f"the share of the blocks {listed} in the update rises by up to {worst:.1f} times "
            f"from {first} to {last}"
        )
    if from_nothing:
        parts.append(
            f"the blocks {block_ranges(from_nothing)} had almost no update in {first} and take a "
            f"real share of it in {last}"
        )
    joined = "; ".join(parts)
    return (
        f"{joined[0].upper()}{joined[1:]} (from {rows[start].name} on): the LoRA concentrates on "
        f"them as it trains. Lower the weight of those blocks to soften it. {VERIFY}"
    )


def concentration_signal(
    rows: Sequence[EpochRow], blocks: Sequence[EpochBlockRow], block_count: int
) -> EpochSignal | None:
    """Blocks whose share of the energy rose by the factor from the first to the last epoch."""
    floor = SIGNIFICANT_SHARE_OF_EVEN / block_count
    rises = {
        b.block: _rise(b, -1, floor)
        for b in blocks
        if is_significant((b.shares[-1],), block_count)
        and _rise(b, -1, floor) >= CONCENTRATION_FACTOR
    }
    if not rises:
        return None
    flagged = [b for b in blocks if b.block in rises]
    start = next(
        k
        for k in range(1, len(rows))
        if any(_rise(b, k, floor) >= CONCENTRATION_FACTOR for b in flagged)
    )
    text = _concentration_text(rows, blocks, rises, start, block_count)
    return EpochSignal(
        "concentrated_growth",
        (start,),
        tuple(sorted(rises)),
        max(rises.values()),
        text,
        Reliability.TO_VERIFY,
    )


def find_signals(
    rows: Sequence[EpochRow], blocks: Sequence[EpochBlockRow], block_count: int
) -> tuple[EpochSignal, ...]:
    """The signals that fire, growth first."""
    found = (growth_signal(rows), concentration_signal(rows, blocks, block_count))
    return tuple(s for s in found if s is not None)
