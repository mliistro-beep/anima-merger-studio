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

_PERCENT = 100.0
_OVERLAP_MAXIMUM = 1.0  # the overlap above chance is 0 to 1: a small value must look small
_SHARE_READING = Reading(
    "the LoRA with more energy in a block changes that block more; what that does to the images "
    "is not known",
    "da verificare su Anima",
)
_OVERLAP_READING = Reading(
    "a high overlap marks the blocks where the two LoRAs most likely push the same directions "
    "and compete; whether that spoils the images is not known",
    "da verificare su Anima",
)
_SMALL_SHARE = (
    "a block where a LoRA has a small share of its energy is not judged, and shows no data"
)


def heatmaps_from_pair(pair: PairResult, *, blocks: int) -> tuple[Heatmap, Heatmap]:
    """(energy difference, overlap above chance) of a pair, over `blocks` blocks."""
    difference: dict[int, float] = {}
    overlap: dict[int, float | None] = {}
    for row in pair.blocks:
        check_block(row.block, blocks, "a row of the pair")
        where = f"the row of block {row.block} of the pair"
        set_once(difference, row.block, _PERCENT * (row.share_a - row.share_b), where)
        measured = row.measures.overlap_adjusted
        set_once(overlap, row.block, measured if row.significant else None, where)
    name_a, name_b = f"LoRA {pair.a + 1}", f"LoRA {pair.b + 1}"
    diff_values, diff_skipped = finite_values(difference.get(n) for n in range(blocks))
    over_values, over_skipped = finite_values(overlap.get(n) for n in range(blocks))
    shares = Heatmap(
        title=f"Energy per block: {name_a} ({pair.name_a}) against {name_b} ({pair.name_b})",
        unit="percentage points of each LoRA's own energy, first minus second",
        mode=Mode.COMPARISON,
        blocks=blocks,
        rows=(HeatRow(ALL_PART, diff_values),),
        reliability="certo",
        reading=_SHARE_READING,
        label_a=name_a,
        label_b=name_b,
        notes=non_finite_notes(diff_skipped),
    )
    above_chance = Heatmap(
        title=f"Overlap above chance per block: {name_a} + {name_b}",
        unit="0 to 1, 0 is what unrelated directions give",
        mode=Mode.SINGLE,
        blocks=blocks,
        rows=(HeatRow(ALL_PART, over_values),),
        fixed_maximum=_OVERLAP_MAXIMUM,
        reliability="certo",
        reading=_OVERLAP_READING,
        notes=(_SMALL_SHARE, *non_finite_notes(over_skipped)),
    )
    return shares, above_chance
