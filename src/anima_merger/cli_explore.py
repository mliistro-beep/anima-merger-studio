"""The `anima-merger explore` command: N temporary merges with random weights, one image each.

Imported by `cli` only when the command is used. It is `grid` with other cells: the same merge
with the random seed of each cell. The plan, the folder, the lock, the hashes, the script, the
resume and the sheet are those of `grid` (`cli_grid.run_planned`); only the plan of the cells, the
first lines and the commands that save each merge (`cli_explore_format.py`) are its own.
"""

import argparse

from anima_merger.cli_explore_format import explore_lines
from anima_merger.cli_explore_plan import make_explore_plan
from anima_merger.cli_grid import run_planned
from anima_merger.cli_grid_format import CANCELLED
from anima_merger.cli_run import guarded


def run_explore(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(
        lambda: run_planned(args, lambda hooks: make_explore_plan(args, hooks), explore_lines),
        cancelled=CANCELLED,
    )
