"""The arguments of `lora-resize` and the usage rules that need more than one of them.

Only argparse and light modules are imported: building this parser never loads torch or
pydantic. A usage error ends with exit code 2 and says what to do.
"""

import argparse
from pathlib import Path

from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_rank_options import (
    FIXED_METHOD,
    add_rank_rule_options,
    check_rank_param,
    method_of,
    rank_value,
)
from anima_merger.core.lora_format import MAX_LORA_RANK

RESIZE_METADATA_MODES = ("first", "merged", "minimal", "all")


def add_resize_options(
    parser: argparse.ArgumentParser, keep: str, lora_formats: tuple[str, ...]
) -> None:
    """Add the options of `lora-resize` after the LoRA and --out; `keep` is the word for keeping
    the type."""
    parser.add_argument(
        "--rank",
        type=rank_value,
        metavar="N",
        help=f"the rank of every module (fixed), or the most a module may get (the other "
        f"methods; without it, the largest rank in the file); from 1 to {MAX_LORA_RANK}. "
        "A module never goes above its own rank",
    )
    add_rank_rule_options(
        parser,
        "how the rank of each module is chosen: fixed (default, the same rank for all, needs "
        "--rank) or a rule that follows the singular values of each module (needs "
        "--rank-param); the rules are explained above",
    )
    parser.add_argument(
        "--source-blocks",
        type=int,
        metavar="N",
        help="the generation (28, 40 or 52 blocks) the LoRA was made for, if you know it. "
        "Without it the stamp of the file is used, else the smallest generation that holds its "
        "blocks (a guess, said in the summary)",
    )
    parser.add_argument(
        "--no-te",
        action="store_true",
        help="leave the text encoder part (lora_te_* modules) of the LoRA out of the result",
    )
    parser.add_argument(
        "--metadata",
        default="first",
        choices=RESIZE_METADATA_MODES,
        help="what the metadata of the result holds besides the recipe: first (default, the "
        "metadata of the LoRA without hash, rank and alpha), merged, minimal or all; the "
        "details are above",
    )
    parser.add_argument(
        "--format",
        default="kohya",
        choices=lora_formats,
        help="the format of the result: kohya (default) or peft; peft cannot hold a text "
        "encoder part",
    )
    parser.add_argument(
        "--precision",
        default=keep,
        choices=(keep, *LORA_PRECISIONS),
        help="the type the result is stored in; keep (default) uses the type of the factors of "
        "the LoRA. There is no fp8: the values of a LoRA are too small for it",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="do not compute the SHA-256 of the source (faster; the recipe then has no hash)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="read the factors and print the ranks, size and energy the resize would give, then "
        "stop: no LoRA is created. --out is still required",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        help="also write one row per module (old and new rank, energy kept) as a CSV table: a "
        "new file ending in .csv, never overwritten",
    )


def check_resize_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the rank options do not fit together."""
    check_rank_param(args, parser)
    if method_of(args) == FIXED_METHOD and args.rank is None:
        parser.error(
            "the fixed method needs --rank N, the rank every module gets (from 1 to "
            f"{MAX_LORA_RANK}, for example --rank 16). Add it, or let the rank follow each "
            "module with --rank-method sv_fro --rank-param 0.95"
        )
