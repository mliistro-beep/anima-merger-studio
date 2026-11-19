"""The maps of `compat` for one pair of LoRAs, from the `PairResult` the check already computed.

Two maps: the energy of each LoRA per block, as a comparison (first minus second, in percentage
points of each one's own energy: positive means the first LoRA is stronger there), and the
overlap above chance, as a single map, only in the blocks both LoRAs have a real share in (the
others are not judged by the report either, and show no data). certo as numbers; whether an
overlap spoils the images is not known.

Scales: the overlap has a known range, so its scale is fixed (0 to 1). The energy difference is a
comparison, always symmetric up to the largest difference found.
"""

from anima_merger.core.compat_types import PairResult
from anima_merger.heatmap.build_common import (
    ALL_PART,
    check_block,
    finite_values,
    non_finite_notes,
    set_once,
)
from anima_merger.heatmap.model import Heatmap, HeatRow, Mode, Reading
from anima_merger.i18n import N_, t

_PERCENT = 100.0
_OVERLAP_MAXIMUM = 1.0  # the overlap above chance is 0 to 1: a small value must look small
_SHARE_READING = N_(
    "the LoRA with more energy in a block changes that block more; what that does to the images "
    "is not known"
)
_OVERLAP_READING = N_(
    "a high overlap marks the blocks where the two LoRAs most likely push the same directions "
    "and compete; whether that spoils the images is not known"
)
_SMALL_SHARE = N_(
    "a block where a LoRA has a small share of its energy is not judged, and shows no data"
)


def heatmaps_from_pair(pair: PairResult, *, blocks: int) -> tuple[Heatmap, Heatmap]:
    """(energy difference, overlap above chance) of a pair, over `blocks` blocks."""
    difference: dict[int, float] = {}
    overlap: dict[int, float | None] = {}
    for row in pair.blocks:
        check_block(row.block, blocks, t("a row of the pair"))
        where = t("the row of block {block} of the pair", block=row.block)
        set_once(difference, row.block, _PERCENT * (row.share_a - row.share_b), where)
        measured = row.measures.overlap_adjusted
        set_once(overlap, row.block, measured if row.significant else None, where)
    name_a = t("LoRA {number}", number=pair.a + 1)
    name_b = t("LoRA {number}", number=pair.b + 1)
    diff_values, diff_skipped = finite_values(difference.get(n) for n in range(blocks))
    over_values, over_skipped = finite_values(overlap.get(n) for n in range(blocks))
    shares = Heatmap(
        title=t(
            "Energy per block: {name_a} ({file_a}) against {name_b} ({file_b})",
            name_a=name_a,
            file_a=pair.name_a,
            name_b=name_b,
            file_b=pair.name_b,
        ),
        unit=t("percentage points of each LoRA's own energy, first minus second"),
        mode=Mode.COMPARISON,
        blocks=blocks,
        rows=(HeatRow(ALL_PART, diff_values),),
        reliability="certo",
        reading=Reading(t(_SHARE_READING), "da verificare su Anima"),
        label_a=name_a,
        label_b=name_b,
        notes=non_finite_notes(diff_skipped),
    )
    above_chance = Heatmap(
        title=t(
            "Overlap above chance per block: {name_a} + {name_b}", name_a=name_a, name_b=name_b
        ),
        unit=t("0 to 1, 0 is what unrelated directions give"),
        mode=Mode.SINGLE,
        blocks=blocks,
        rows=(HeatRow(ALL_PART, over_values),),
        fixed_maximum=_OVERLAP_MAXIMUM,
        reliability="certo",
        reading=Reading(t(_OVERLAP_READING), "da verificare su Anima"),
        notes=(t(_SMALL_SHARE), *non_finite_notes(over_skipped)),
    )
    return shares, above_chance
