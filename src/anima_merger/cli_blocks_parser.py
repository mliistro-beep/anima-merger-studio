"""The options of `blocks`: those of `generate` (one `--model`, no merge) and the choice of the
blocks to try. Only argparse and the pure modules are imported, so building the parser (and
`--help`) never loads torch or pydantic.

The first `--lora` is the LoRA that is analysed; any other `--lora` stays as it is in every cell.
The rules that need no file are checked here; the blocks the LoRA really has weights in, and the
block count of the model, are checked when the command runs.
"""

import argparse
import math
from pathlib import Path

from anima_merger.cli_generate_parser import add_generate_options, check_base_args
from anima_merger.cli_lora_groups import GROUPS_DEST
from anima_merger.preview.block_ranges import (
    LIST_EXAMPLE,
    BlockListError,
    check_cell_count,
    parse_block_list,
)
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.runtime.paths import DEFAULT_IMAGES_HELP

DEFAULT_VALUE = 0.0
DEFAULT_GROUPS = 4
UNCHANGED_VALUE = 1.0
VALUE_LIMIT = 10.0  # MAX_STRENGTH of the request, which needs pydantic (a test compares them)
_NEEDS_LORA = (
    "blocks needs the LoRA to analyse: add --lora FILE (and --strength S if it is not used at 1). "
    "A second --lora stays as it is in every cell"
)


def _value(text: str) -> float:
    try:
        number = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text[:40]!r} is not a number. Write a number like 0, 0.5 or -0.5 (a point is the "
            "decimal separator)"
        ) from None
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError(
            f"{text[:40]!r} is not a finite number. Write a number like 0, 0.5 or -0.5"
        )
    if abs(number) > VALUE_LIMIT:
        raise argparse.ArgumentTypeError(
            f"{text[:40]!r} is outside the limits: use a value between -{VALUE_LIMIT:g} and "
            f"{VALUE_LIMIT:g} (0 removes the blocks, 1 leaves them as they are)"
        )
    return number


def add_blocks_options(parser: argparse.ArgumentParser) -> None:
    """The options of `generate` (but its `--out`, `--merge` and the merge options), the value,
    the groups or the list of blocks, and the folder."""
    add_generate_options(parser, with_out=False, with_merge=False)
    parser.add_argument(
        "--value",
        type=_value,
        metavar="V",
        default=DEFAULT_VALUE,
        help="the strength multiplier of the blocks being tried, between "
        f"-{VALUE_LIMIT:g} and {VALUE_LIMIT:g} (default {DEFAULT_VALUE:g}: the blocks are "
        "removed; 0.5 halves them, 1 leaves them as they are, a negative value subtracts them)",
    )
    parser.add_argument(
        "--groups",
        type=int,
        metavar="N",
        help="split the blocks the LoRA has weights in into N runs of consecutive blocks, one "
        f"cell each (default {DEFAULT_GROUPS}); not with --blocks",
    )
    parser.add_argument(
        "--blocks",
        metavar="LIST",
        help=f"instead of --groups: the blocks to try, as blocks and ranges like {LIST_EXAMPLE}; "
        "each item makes one cell",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="the folder of the cells (new, or empty, or the folder of the same run, which is "
        "resumed). Default: a new folder blocks_MODEL_DATE-TIME in the folder of the images of "
        f"the settings, else {DEFAULT_IMAGES_HELP}. At most {MAX_CELLS} "
        "cells with the reference and the LoRA off",
    )


def check_blocks_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the options do not fit; `args.group_count` (None with
    `--blocks`) and `args.block_items` (None with groups) are left for the run."""
    check_base_args(args, parser)
    if not getattr(args, GROUPS_DEST):
        parser.error(_NEEDS_LORA)
    if getattr(args, GROUPS_DEST)[0].strength == 0:
        parser.error(
            "--strength 0 on the LoRA to analyse means it is not applied, so every cell would be "
            "the same as the reference and as the LoRA off. Give the strength the LoRA is used "
            "at, for example 1"
        )
    if args.value == UNCHANGED_VALUE:
        parser.error(
            f"--value {UNCHANGED_VALUE:g} leaves the blocks as they are, so every cell would be "
            "the same as the reference. Use another value, for example 0 (remove the blocks) or "
            "0.5 (halve them)"
        )
    if args.groups is not None and args.blocks is not None:
        parser.error(
            "--groups and --blocks both say which blocks to try: give one of them, not both"
        )
    args.group_count = None
    args.block_items = None
    try:
        if args.blocks is not None:
            args.block_items = parse_block_list(args.blocks)  # checks the count too
            return
        args.group_count = DEFAULT_GROUPS if args.groups is None else args.groups
        if args.group_count < 1:
            raise BlockListError(f"--groups needs 1 or more groups, not {args.group_count}")
        check_cell_count(args.group_count, "--groups")
    except BlockListError as error:
        parser.error(str(error))
