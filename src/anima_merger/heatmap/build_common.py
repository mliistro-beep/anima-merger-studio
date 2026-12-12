"""What the builders of the maps share: values from a result are used as they are, a value that
is not finite is left out and said so, a block that does not exist is refused, and so is a
block given twice."""

import math
from collections.abc import Iterable

from anima_merger.heatmap.errors import InvalidHeatmapData
from anima_merger.i18n import t, tn

ALL_PART = "all"


def check_block(block: int, blocks: int, what: str) -> None:
    """Refuse a block number outside 0..blocks-1: the result and its block count disagree."""
    if not 0 <= block < blocks:
        raise InvalidHeatmapData(
            t(
                "{what} is in block {block}, but the result has {blocks} blocks (0 to {last}). "
                "The result is inconsistent: run the command again on the files",
                what=what,
                block=block,
                blocks=blocks,
                last=blocks - 1,
            )
        )


def set_once[K, V](values: dict[K, V], key: K, value: V, what: str) -> None:
    """Store `value` under `key`; a second value for the same key is refused (the result holds
    two numbers for one block and the map would silently keep one of them)."""
    if key in values:
        raise InvalidHeatmapData(
            t(
                "{what} is given twice. The result is inconsistent: run the command again on the "
                "files",
                what=what,
            )
        )
    values[key] = value


def finite_values(
    raw: Iterable[float | None],
) -> tuple[tuple[float | None, ...], int]:
    """The values with every NaN or infinity replaced by None, and how many there were."""
    values = tuple(raw)
    cleaned = tuple(None if v is not None and not math.isfinite(v) else v for v in values)
    return cleaned, sum(1 for a, b in zip(values, cleaned, strict=True) if a is not b)


def non_finite_notes(count: int) -> tuple[str, ...]:
    """The note for `count` values that were not finite, or none."""
    if not count:
        return ()
    return (
        tn(
            "{count} value was not a finite number (NaN or infinity), so the block is shown as "
            "no data. Run 'analyze' on the file to find the damaged tensors",
            "{count} values were not a finite number (NaN or infinity), so the block is shown "
            "as no data. Run 'analyze' on the file to find the damaged tensors",
            count,
        ),
    )
