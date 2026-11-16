"""What `blocks` finds out before it starts anything: the plan of a grid whose cells are the
reference, the groups of blocks and the LoRA off (`preview/blocks_cells.py`).

The plan of `grid` does the rest (the base like `generate`, the folder, the memory, the loads and
the estimate); this only chooses the cells. The first `--lora` is the one analysed, and the blocks
come from what that file has weights in, found with the other checks of the LoRAs.
"""

import argparse
from dataclasses import replace
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_plan import Hooks, Plan
from anima_merger.cli_grid_plan import GridPlan, make_grid_plan
from anima_merger.preview.blocks_cells import (
    BlockSelection,
    block_cells,
    blocks_spec,
    group_selections,
    item_selections,
)
from anima_merger.preview.grid_axes import Axis
from anima_merger.preview.grid_cells import Cell

BLOCKS_PREFIX = "blocks"
ANALYSED = 0  # the first --lora


def _again_problems(plan: Plan) -> list[str]:
    """The analysed LoRA given again (the same file, also through a link): the scale reaches one
    copy only, so it is refused here with the numbers of the LoRAs, not later by the request."""
    analysed = plan.loras[ANALYSED]
    file = Path(analysed.path).resolve()
    return [
        f"LoRA {analysed.number} ({safe_text(analysed.path.name)}) is given again as LoRA "
        f"{other.number}, and the scale of the blocks would reach only one of the two. Give the "
        "file once (add the two strengths into one)"
        for other in plan.loras[ANALYSED + 1 :]
        if Path(other.path).resolve() == file
    ][:1]


MIN_BLOCKS_CELLS = 3  # the reference, at least one group, the LoRA off


def _selections(
    args: argparse.Namespace, plan: Plan
) -> tuple[tuple[BlockSelection, ...], list[str]]:
    lora = plan.loras[ANALYSED]
    if lora.problem is not None:  # said with the other problems of the plan
        return (), []
    again = _again_problems(plan)
    if again:
        return (), again
    if args.block_items is None:
        return group_selections(lora.blocks, args.group_count), []
    return item_selections(args.block_items, lora.blocks, plan.request.blocks)


def blocks_layout(
    args: argparse.Namespace, plan: Plan
) -> tuple[tuple[Axis, ...], tuple[Cell, ...], list[str]]:
    """The axis and the cells of the run, and what is wrong with the blocks asked for;
    BlockListError when the groups cannot be made."""
    selections, problems = _selections(args, plan)
    axis, cells = block_cells(plan.request, ANALYSED, selections, args.value)
    return (axis,), cells, problems


def make_blocks_plan(args: argparse.Namespace, hooks: Hooks) -> GridPlan:
    """The plan of `grid` for these cells, which also says which cells are the reference, the
    groups and the LoRA off, so that the script scores them."""
    plan = make_grid_plan(args, hooks, blocks_layout, BLOCKS_PREFIX)
    if len(plan.cells) < MIN_BLOCKS_CELLS:
        return plan  # no group of blocks could be made: the problems say why and stop the run
    return replace(plan, blocks=blocks_spec(plan.cells, ANALYSED))
