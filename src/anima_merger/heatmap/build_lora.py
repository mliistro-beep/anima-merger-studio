"""The map of `analyze` for a LoRA: the share of the energy of the update in each block, whole
and per component (self_attn, cross_attn, mlp, adaln: only those the LoRA has modules in).

The numbers are the `CellRow`s the analysis already computed, as a percentage of the energy of
the whole transformer. certo for the file; where the update is, not what it changes. Several
modules in one block and part are summed (that is what the share of a block is). The scale is
open (0 to the largest share): the shares split 100 over all the blocks, so a fixed 0 to 100 scale
would draw every block at the lowest level and hide where the energy is.
"""

import math
from collections.abc import Iterable, Sequence
from typing import get_args

from anima_merger.core.arch import Component
from anima_merger.core.lora_analysis_types import CellRow, LoraAnalysis
from anima_merger.heatmap.build_common import ALL_PART, check_block, finite_values, non_finite_notes
from anima_merger.heatmap.errors import NothingToMap
from anima_merger.heatmap.model import Heatmap, HeatRow, Mode, Reading
from anima_merger.i18n import N_, t

_PERCENT = 100.0
_COMPONENT_ORDER: tuple[str, ...] = get_args(Component)
_READING = N_(
    "the blocks with more energy are where this LoRA changes the model most; what that does to "
    "the images is not known"
)


def _nothing_to_map(analysis: LoraAnalysis) -> NothingToMap:
    if analysis.weights_note:
        return NothingToMap(
            t(
                "{note} There are no weights measured to draw, so no map is made",
                note=analysis.weights_note,
            )
        )
    return NothingToMap(
        t(
            "the weights were not read (--header-only), so there is no energy to draw. Run "
            "'analyze' without --header-only to get the map"
        )
    )


def _ordered(parts: set[str]) -> list[str]:
    known = [part for part in _COMPONENT_ORDER if part in parts]
    return known + sorted(parts - set(known))


def shares_by_part(
    cells: Iterable[CellRow], blocks: int, parts: Sequence[str]
) -> tuple[dict[str | None, tuple[float | None, ...]], int]:
    """The shares in percent, summed per block: the key None is the whole block (every cell in
    it), a part name is the cells of that component. A block with no cell has None. Returns the
    values and how many sums were not finite (those are left out as None)."""
    per_part: dict[tuple[int, str], list[float]] = {}
    per_block: dict[int, list[float]] = {}
    for cell in cells:
        if cell.block is None:
            continue
        per_block.setdefault(cell.block, []).append(cell.share)
        if cell.component is not None:
            per_part.setdefault((cell.block, cell.component), []).append(cell.share)

    def summed(found: list[float] | None) -> float | None:
        return None if not found else _PERCENT * math.fsum(found)

    values: dict[str | None, tuple[float | None, ...]] = {}
    skipped = 0
    for part in (None, *parts):
        raw = [
            summed(per_block.get(block) if part is None else per_part.get((block, part)))
            for block in range(blocks)
        ]
        values[part], count = finite_values(raw)
        skipped += count
    return values, skipped


def heatmap_from_lora(analysis: LoraAnalysis) -> Heatmap:
    """A row for all the components together and one per component present. Raises
    `NothingToMap` for a LoRA whose weights were not measured."""
    weights = analysis.weights
    if weights is None:
        raise _nothing_to_map(analysis)
    blocks = weights.block_count
    in_blocks = [cell for cell in weights.cells if cell.block is not None]
    for cell in in_blocks:
        check_block(cell.block or 0, blocks, "a cell of the weights")
    if not in_blocks:
        raise NothingToMap(
            t("the LoRA has no module in the main blocks, so there is no block to draw")
        )
    parts = _ordered({cell.component for cell in in_blocks if cell.component is not None})
    values, skipped = shares_by_part(in_blocks, blocks, parts)
    return Heatmap(
        title=t("Share of the energy of the update per block"),
        unit=t("% of the energy of the whole transformer"),
        mode=Mode.SINGLE,
        blocks=blocks,
        rows=tuple(HeatRow(part if part else ALL_PART, row) for part, row in values.items()),
        reliability="certo",
        reading=Reading(t(_READING), "da verificare su Anima"),
        notes=non_finite_notes(skipped),
    )
