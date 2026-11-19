"""The map of `analyze` for a checkpoint: the L2 norm of the weights of each block.

The numbers are the `NormRow`s the analysis already computed (certo for the file). The norm says
how big the weights of a block are, not what the block does. The scale is open (0 to the
largest norm): a norm has no upper limit.
"""

from anima_merger.core.analyze_types import CheckpointAnalysis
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

_READING = N_(
    "a large norm says that the weights of that block are large, not what the block does to the "
    "images"
)


def heatmap_from_checkpoint(analysis: CheckpointAnalysis) -> Heatmap:
    """One row, one value per block. Raises `NothingToMap` when the weights were not read, the
    file was rejected or no block has a norm."""
    if analysis.rejection is not None or analysis.block_count is None:
        raise NothingToMap(
            t(
                "the structure check rejected this file (or its blocks could not be read), so "
                "there are no norms to draw. Read the error above and fix the file first"
            )
        )
    if analysis.scan is None:
        raise NothingToMap(
            t(
                "the weights were not read (--header-only), so there are no norms to draw. Run "
                "'analyze' without --header-only to get the map"
            )
        )
    blocks = analysis.block_count
    norms: dict[int, float] = {}
    for row in analysis.scan.norms:
        if row.block is not None:
            check_block(row.block, blocks, f"the norm {row.label!r}")
            set_once(norms, row.block, row.l2_norm, f"the norm of block {row.block}")
    if not norms:
        raise NothingToMap(
            t(
                "the analysis found no block with a norm, so there is nothing to draw. Run "
                "'analyze' without --header-only on an Anima checkpoint"
            )
        )
    values, skipped = finite_values(norms.get(block) for block in range(blocks))
    return Heatmap(
        title=t("L2 norm of the weights per block"),
        unit=t("L2 norm"),
        mode=Mode.SINGLE,
        blocks=blocks,
        rows=(HeatRow(ALL_PART, values),),
        reliability="certo",
        reading=Reading(t(_READING), "da verificare su Anima"),
        notes=non_finite_notes(skipped),
    )
