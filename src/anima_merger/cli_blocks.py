"""The `anima-merger blocks` command: the cells of the Effective Block Analyzer.

Imported by `cli` only when the command is used. It is `grid` with other cells: the reference,
one cell for each group of blocks of the LoRA scaled to `--value`, and the LoRA off. The plan,
the folder, the lock, the hashes, the script, the resume and the sheet are those of `grid`
(`cli_grid.run_planned`); only the plan of the cells and the first lines are its own. The scale
of the blocks is applied by the generation script while the LoRA is read
(`runtime_scripts/generate.py`).
"""

import argparse

from anima_merger.cli_blocks_format import blocks_lines
from anima_merger.cli_blocks_plan import make_blocks_plan
from anima_merger.cli_grid import run_planned
from anima_merger.cli_grid_format import CANCELLED
from anima_merger.cli_run import guarded
from anima_merger.preview.block_ranges import BlockListError


def run_blocks(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(
        lambda: run_planned(
            args,
            lambda hooks: make_blocks_plan(args, hooks),
            lambda plan: blocks_lines(plan, args.value),
            usage_errors=(BlockListError,),
        ),
        cancelled=CANCELLED,
    )
