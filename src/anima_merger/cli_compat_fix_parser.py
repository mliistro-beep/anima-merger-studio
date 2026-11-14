"""The arguments of `compat-fix` and the values they take.

Only argparse and light modules are imported: building this parser never loads torch or pydantic.
A usage error ends with exit code 2 and says what to do; the value that was refused is echoed
shortened and escaped (`short_text`), whatever its length. The names of the metadata modes, the
sides and the word for every direction are written here because their enum or constants live in
modules that need pydantic; a unit test checks that they match.
"""

import argparse
import math
from pathlib import Path

from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.core.arch import GENERATIONS
from anima_merger.core.compat_fix_thresholds import FULL_AMOUNT, MAX_FIX_RANK, PAPER_SOFT_AMOUNT
from anima_merger.core.io import short_text

FIX_METADATA_MODES = ("first", "merged", "minimal", "all")
SIDES = ("output", "input")
ALL_DIRECTIONS = "all"
_MOST_BLOCKS = max(GENERATIONS)  # the largest generation: no LoRA has a block above this
_BLOCKS_EXAMPLE = "--blocks 0-13,20 (blocks 0 to 13 and block 20)"


def amount_value(text: str) -> float:
    """`--amount`: a finite number from 0 to 1, written with ASCII digits. Minus zero is zero."""
    try:
        value = float(text) if text.isascii() else math.nan
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and 0.0 <= value <= FULL_AMOUNT):
        raise argparse.ArgumentTypeError(
            f"the amount must be a number from 0 to 1, not {short_text(text)}. Use 1 to remove "
            f"all the part the two LoRAs have in common, a smaller number such as "
            f"{PAPER_SOFT_AMOUNT:.2f} "
            "(the soft projection of the paper) to remove only a share of it, or 0 to change "
            "nothing"
        )
    return 0.0 if value == 0.0 else value


def _whole_number(text: str) -> int | None:
    """The value of a number written with ASCII digits only, None when it is not one (or has
    thousands of digits, which Python refuses to read)."""
    if not (text.isascii() and text.isdigit()):
        return None
    try:
        return int(text)
    except ValueError:
        return None


def directions_value(text: str) -> int | str:
    """`--directions`: `all`, or a whole number from 1 to the largest rank a module can have."""
    if text == ALL_DIRECTIONS:
        return ALL_DIRECTIONS
    number = _whole_number(text)
    if number is not None and 1 <= number <= MAX_FIX_RANK:
        return number
    raise argparse.ArgumentTypeError(
        f"the directions must be 'all' or a whole number from 1 to {MAX_FIX_RANK}, not "
        f"{short_text(text)}. Use 'all' to remove every direction of the reference, or a number "
        "such as 4 for its 4 strongest directions in each module"
    )


def _block_range(item: str) -> range:
    first, dash, last = item.partition("-")
    parts = (first, last) if dash else (first, first)
    if not all(p.strip().isascii() and p.strip().isdigit() for p in parts):
        raise ValueError(item)
    low, high = (int(p) for p in parts)
    if low > high or high >= _MOST_BLOCKS:
        raise ValueError(item)
    return range(low, high + 1)


def parse_block_list(text: str) -> frozenset[int]:
    """`--blocks`: block numbers and inclusive ranges separated by commas, `0-13,20`."""
    try:
        blocks = frozenset(n for item in text.split(",") for n in _block_range(item.strip()))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"the blocks must be block numbers and ranges separated by commas, for example "
            f"{_BLOCKS_EXAMPLE}, with numbers from 0 to {_MOST_BLOCKS - 1}, not "
            f"{short_text(text)}. Leave --blocks out to correct every block"
        ) from error
    return blocks


def add_compat_fix_options(parser: argparse.ArgumentParser, keep: str) -> None:
    """Add the options of `compat-fix`; `keep` is the word for keeping the stored type."""
    parser.add_argument(
        "--side",
        default="output",
        choices=SIDES,
        help="which side of each module is corrected: output (default) changes the up matrices, "
        "input (as in the paper) the down matrices; the difference is explained above",
    )
    parser.add_argument(
        "--amount",
        type=amount_value,
        default=FULL_AMOUNT,
        metavar="X",
        help="how much of the common part is removed, from 0 (nothing) to 1 (all of it, the "
        f"default); {PAPER_SOFT_AMOUNT:.2f} is the soft projection of the paper",
    )
    parser.add_argument(
        "--directions",
        type=directions_value,
        default=ALL_DIRECTIONS,
        metavar="N",
        help="how many of the strongest directions of the reference are removed in each "
        f"module: all (default) or a number from 1 to {MAX_FIX_RANK}",
    )
    parser.add_argument(
        "--blocks",
        type=parse_block_list,
        metavar="LIST",
        help="correct only these blocks, as numbers and inclusive ranges separated by commas "
        "(for example 0-13,20); the other blocks are copied as they are. Without it every "
        "block is corrected",
    )
    parser.add_argument(
        "--precision",
        default=keep,
        choices=(keep, *LORA_PRECISIONS),
        help="the type the result is stored in; keep (default) uses the type of the LoRA to "
        "fix. There is no fp8: the values of a LoRA are too small for it",
    )
    parser.add_argument(
        "--metadata",
        default="first",
        choices=FIX_METADATA_MODES,
        help="what the metadata of the result holds besides the recipe: first (default, the "
        "metadata of the LoRA to fix without what the fix makes false), merged, minimal or all; "
        "the details are above",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="do not compute the SHA-256 of the sources (faster; the recipe then has no hashes)",
    )
    for option, who in (
        ("--keep-source-blocks", "reference"),
        ("--fix-source-blocks", "LoRA to fix"),
    ):
        parser.add_argument(
            option,
            type=int,
            metavar="N",
            help=f"the generation (28, 40 or 52 blocks) the {who} was made for, if you know it. "
            "Without it the stamp of the file is used, else the smallest generation that holds "
            "its blocks (a guess, said in the summary). Both must be of the same generation",
        )
    parser.add_argument(
        "--check",
        action="store_true",
        help="read the factors, compute everything and print the report, then stop: no LoRA is "
        "created. --out is still required",
    )
    parser.add_argument(
        "--json",
        type=Path,
        metavar="FILE",
        help="also write the full report and the recipe as a JSON file (a new file ending in "
        ".json; never overwritten; also with --check)",
    )


def add_compat_fix_files(parser: argparse.ArgumentParser, out_help: str) -> None:
    """Add the three files of the command: the reference, the LoRA to fix and the output."""
    parser.add_argument(
        "--keep",
        type=Path,
        required=True,
        metavar="FILE",
        help="the reference LoRA: it is kept as it is (only read)",
    )
    parser.add_argument(
        "--fix",
        type=Path,
        required=True,
        metavar="FILE",
        help="the LoRA to write again as a new file, without the part it has in common with "
        "the reference (only read)",
    )
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=out_help)
