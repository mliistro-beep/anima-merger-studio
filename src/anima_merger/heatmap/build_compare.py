"""The map of `compare`: how far apart A and B are in each block, whole and per component.

The numbers are the `DistanceStats.relative` the comparison already computed (the norm of the
difference over the norm of A), as a percentage. A distance has no direction, so this is a single
map. certo for the two files; where they differ, not what changes in the images. The scale is
open (0 to the largest distance): a relative distance has no upper limit (it passes 100 % when
the difference is larger than the model).
"""

from anima_merger.core.analyze_compare_types import Comparison, DistanceStats
from anima_merger.heatmap.build_common import (
    ALL_PART,
    check_block,
    finite_values,
    non_finite_notes,
    set_once,
)
from anima_merger.heatmap.errors import NothingToMap
from anima_merger.heatmap.model import Heatmap, HeatRow, Mode, Reading
from anima_merger.i18n import N_, t

_PERCENT = 100.0
_READING = N_("a large distance says where the two models differ, not what changes in the images")
_SWAPPED = N_(
    "the files were swapped so that the larger model is A (nothing is written, so the order "
    "only changes the model the relative distance is measured against)"
)


def _percent(stats: DistanceStats | None) -> float | None:
    return None if stats is None or stats.relative is None else _PERCENT * stats.relative


def heatmap_from_comparison(comparison: Comparison) -> Heatmap:
    """A row for the whole block and one per component the blocks have. Raises `NothingToMap`
    when no block could be compared."""
    blocks = comparison.blocks_a
    total: dict[int, float | None] = {}
    parts: dict[str, dict[int, float | None]] = {}
    for block in comparison.blocks:
        check_block(block.block, blocks, "a distance")
        set_once(total, block.block, _percent(block.stats), f"the distance of block {block.block}")
        for component in block.components:
            set_once(
                parts.setdefault(component.component, {}),
                block.block,
                _percent(component.stats),
                f"the distance of {component.component!r} in block {block.block}",
            )
    if all(value is None for value in total.values()):
        raise NothingToMap(
            t(
                "nothing could be compared block by block, so there is no distance to draw. "
                "Check the 'Not compared' list of the report"
            )
        )
    skipped = 0
    rows = []
    for name, by_block in ((ALL_PART, total), *parts.items()):
        values, count = finite_values(by_block.get(block) for block in range(blocks))
        skipped += count
        rows.append(HeatRow(name, values))
    return Heatmap(
        title=t("Distance between A and B per block (relative to the norm of A)"),
        unit=t("% of the norm of A"),
        mode=Mode.SINGLE,
        blocks=blocks,
        rows=tuple(rows),
        reliability="certo",
        reading=Reading(t(_READING), "da verificare su Anima"),
        notes=(*((t(_SWAPPED),) if comparison.swapped else ()), *non_finite_notes(skipped)),
    )
