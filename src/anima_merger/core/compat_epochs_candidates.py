"""Candidate epochs worth a preview (no torch), at most `MAX_CANDIDATES`, without repeats.

1. The earliest epoch that is not the final one whose direction is already that of the final
   epoch (cosine at least `STABLE_DIRECTION_COSINE`) and after which the LoRA moves less than
   `SMALL_MOVEMENT`: "after this epoch the LoRA changes little".
2. The last epoch before the first sign of overcooking (only when there is a signal), when that
   epoch is not the first one and its own direction is already the final one (a signal that
   starts while the LoRA is still turning has no epoch worth proposing before it).
3. The final epoch at the strength that matches the first candidate, only when the final epoch
   only got stronger (cosine with the previous epoch at least `SAME_DIRECTION_COSINE`) and that
   strength is below `FINAL_STRENGTH_BELOW` (at about 1 it would be the final epoch as it is).

An epoch found by two rules is listed once with both reasons. Weights alone do not tell the
quality of the images: every candidate is to verify on Anima, with previews.
"""

from collections.abc import Sequence

from anima_merger.core.compat_epochs_thresholds import (
    FINAL_STRENGTH_BELOW,
    MAX_CANDIDATES,
    SAME_DIRECTION_COSINE,
    SMALL_MOVEMENT,
    STABLE_DIRECTION_COSINE,
)
from anima_merger.core.compat_epochs_types import EpochCandidate, EpochRow, EpochSignal
from anima_merger.core.safety_types import Reliability

CAUTION = "Weights alone do not tell the quality of the images, previews do: to verify on Anima."


def _first_stable(rows: Sequence[EpochRow]) -> tuple[int, float, float] | None:
    """(position, cosine with the final epoch, movement of the next epoch) of the first epoch
    that is stable, or None."""
    for current, following in zip(rows, rows[1:], strict=False):
        if (
            current.cosine_final is not None
            and current.cosine_final >= STABLE_DIRECTION_COSINE
            and following.movement is not None
            and following.movement < SMALL_MOVEMENT
        ):
            return current.position, current.cosine_final, following.movement
    return None


def _before_signal(rows: Sequence[EpochRow], signals: Sequence[EpochSignal]) -> int | None:
    """The epoch before the first sign of overcooking, when it is worth proposing."""
    if not signals:
        return None
    before = min(epoch for s in signals for epoch in s.epochs) - 1
    if before < 1:
        return None
    cosine = rows[before].cosine_final
    return before if cosine is not None and cosine >= STABLE_DIRECTION_COSINE else None


def pick_candidates(
    rows: Sequence[EpochRow], signals: Sequence[EpochSignal]
) -> tuple[EpochCandidate, ...]:
    """The candidate epochs; see the module text."""
    found: list[tuple[int, str, float | None]] = []
    stable = _first_stable(rows)
    if stable is not None:
        position, cosine, movement = stable
        reason = (
            "after this epoch the LoRA changes little: its direction is already that of the "
            f"final epoch (cosine {cosine:.3f}) and the next epoch moves it by only "
            f"{movement:.0%}."
        )
        found.append((position, reason, None))
    before = _before_signal(rows, signals)
    if before is not None:
        found.append((before, "it is the last epoch before the first sign of overcooking.", None))
    if stable is not None:
        found.extend(_final_at_strength(rows, rows[stable[0]]))
    return _merged(rows, found)[:MAX_CANDIDATES]


def _final_at_strength(rows: Sequence[EpochRow], stable: EpochRow) -> list[tuple[int, str, float]]:
    """The final epoch at the strength of the stable one, when it only got stronger and that
    strength is clearly below 1."""
    final, equivalent = rows[-1], stable.strength_equivalent_final
    if equivalent is None or final.cosine_previous is None:
        return []
    if final.cosine_previous < SAME_DIRECTION_COSINE or equivalent >= FINAL_STRENGTH_BELOW:
        return []
    reason = (
        f"the final epoch at strength {equivalent:.2f} is about the size of {stable.name}, so it "
        "gives that epoch from the final file."
    )
    return [(final.position, reason, equivalent)]


def _merged(
    rows: Sequence[EpochRow], found: Sequence[tuple[int, str, float | None]]
) -> tuple[EpochCandidate, ...]:
    reasons: dict[int, list[str]] = {}
    strengths: dict[int, float | None] = {}
    for position, reason, strength in found:
        reasons.setdefault(position, []).append(reason)
        strengths.setdefault(position, strength)
    return tuple(
        EpochCandidate(
            position,
            rows[position].name,
            rows[position].epoch,
            f"{_sentence(' Also: '.join(texts))} {CAUTION}",
            strengths[position],
            Reliability.TO_VERIFY,
        )
        for position, texts in reasons.items()
    )


def _sentence(text: str) -> str:
    return text[0].upper() + text[1:]
