"""The `anima-merger recipe` command: print the recipe stored in a merged file.

Only the header is read and torch is never loaded, so the command is instant.
"""

import argparse

from anima_merger.cli import print_lines
from anima_merger.cli_recipe_format import no_recipe_line, recipe_lines
from anima_merger.cli_run import guarded
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_any_recipe


def _show(args: argparse.Namespace) -> None:
    recipe = read_any_recipe(read_header(args.file))
    if recipe is None:
        print_lines([no_recipe_line(args.file)])
        return
    print_lines(recipe_lines(recipe, args.file))


def run_recipe(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _show(args), cancelled="Cancelled.")
