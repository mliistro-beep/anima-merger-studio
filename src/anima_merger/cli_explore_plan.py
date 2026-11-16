"""What `explore` finds out before it starts anything: the plan of a grid whose cells are the same
merge with random weights from a seed of its own (`preview/explore_cells.py`).

The plan of `grid` does the rest (the base like `generate --merge`, the folder, the checks of each
merge, the memory, the loads and the estimate); this only chooses the cells and puts the explore
seed in the definition of the folder, so that a folder is resumed only by the same run.
"""

import argparse
from dataclasses import replace

from anima_merger.cli_generate_plan import Hooks, Plan
from anima_merger.cli_grid_plan import GridPlan, make_grid_plan
from anima_merger.preview.explore_cells import explore_cells
from anima_merger.preview.grid_axes import Axis
from anima_merger.preview.grid_cells import Cell

EXPLORE_PREFIX = "explore"


def explore_layout(
    args: argparse.Namespace, plan: Plan
) -> tuple[tuple[Axis, ...], tuple[Cell, ...], list[str]]:
    """The axis and the cells of the run: one for each weight seed."""
    axis, cells = explore_cells(plan.request, args.weight_seeds)
    return (axis,), cells, []


def make_explore_plan(args: argparse.Namespace, hooks: Hooks) -> GridPlan:
    """The plan of `grid` for these cells. The merge of the base plan has no weights of its own
    (each cell draws them), so it is not shown as the merge of the run, and a problem of the
    sources that the base and a cell both found is said once."""
    plan = make_grid_plan(
        args, hooks, explore_layout, EXPLORE_PREFIX, explore_seed=args.explore_seed
    )
    return replace(
        plan,
        plan=replace(plan.plan, merge=None),
        problems=tuple(dict.fromkeys(plan.problems)),
    )
