"""The arguments of `extract` and the usage rules that need more than one of them.

Only argparse and light modules are imported: building this parser never loads torch or
pydantic. The default rank and the names of the groups are written here because the core enum
lives in a module that needs pydantic; a unit test checks that they match the core. A usage
error ends with exit code 2 and says what to do.
"""

import argparse
from pathlib import Path
from typing import Final

from anima_merger.cli_lora_merge_parser import LORA_PRECISIONS
from anima_merger.cli_rank_options import (
    FIXED_METHOD,
    add_rank_rule_options,
    check_rank_param,
    rank_value,
)
from anima_merger.core.lora_format import MAX_LORA_RANK

DEFAULT_RANK: Final = 32
INCLUDE_GROUPS: Final = ("adaln", "llm_adapter")
EXTRACT_METHODS: Final = (FIXED_METHOD, "sv_ratio", "sv_fro")
_WHOLE_SPECTRUM_ADVICE: Final = (
    "That rule needs every singular value of each module, and an extraction at a low rank never "
    "has them. Extract at a high rank (for example --rank 128) and then use lora-resize with "
    "that rule, which computes it exactly. Here you can use fixed, sv_ratio or sv_fro"
)


def include_groups(text: str) -> tuple[str, ...]:
    """argparse type of `--include`: the names in `text` (comma separated), each once, in the
    order given."""
    names = text.split(",")
    unknown = [name for name in names if name not in INCLUDE_GROUPS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a list of groups of modules: attention and MLP are always included; "
            "--include takes adaln and/or llm_adapter, as a comma separated list, for example "
            "--include adaln,llm_adapter"
        )
    return tuple(dict.fromkeys(names))


def add_extract_options(
    parser: argparse.ArgumentParser, keep: str, lora_formats: tuple[str, ...]
) -> None:
    """Add the options of `extract` besides --out; `keep` is the word for keeping the type."""
    parser.add_argument(
        "--base",
        type=Path,
        required=True,
        metavar="FILE",
        help="the base checkpoint A (only read); the LoRA is what must be added to it to get "
        "the tuned one. Not a positional: swapping the two would silently give the opposite LoRA",
    )
    parser.add_argument(
        "--tuned",
        type=Path,
        required=True,
        metavar="FILE",
        help="the tuned checkpoint B, the result of training or merging A (only read)",
    )
    parser.add_argument(
        "--rank",
        type=rank_value,
        metavar="N",
        help=f"the rank of every module (fixed), or the most a module may get (sv_ratio, "
        f"sv_fro); from 1 to {MAX_LORA_RANK}, default {DEFAULT_RANK}. A module never goes above "
        "its own size",
    )
    add_rank_rule_options(
        parser,
        "how the rank of each module is chosen: fixed (default, --rank for all) or sv_ratio / "
        "sv_fro, which follow the singular values of each module (they need --rank-param); "
        "sv_cumulative and sv_knee are not available here, see above",
        EXTRACT_METHODS,
        _WHOLE_SPECTRUM_ADVICE,
    )
    parser.add_argument(
        "--include",
        type=include_groups,
        default=(),
        metavar="GROUPS",
        help="more groups of modules besides attention and MLP (always included): adaln, "
        "llm_adapter, as a comma separated list, for example adaln,llm_adapter",
    )
    parser.add_argument(
        "--format",
        default="kohya",
        choices=lora_formats,
        help="the format of the result: kohya (default) or peft",
    )
    parser.add_argument(
        "--precision",
        default=keep,
        choices=(keep, *LORA_PRECISIONS),
        help="the type the result is stored in; keep (default) uses the widest type the "
        "tuned checkpoint stores its weights in. There is no fp8: the values of a LoRA are "
        "too small for it",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="do not compute the SHA-256 of the two checkpoints (saves a full extra read of "
        "both; the recipe then has no hashes)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="read the headers only and print the findings, the candidate modules, the size "
        "and the disk space, then stop: no weight is read and nothing is created. --out is "
        "still required",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        help="also write one row per module (group, block, rank, energy kept, change) as a CSV "
        "table: a new file ending in .csv, never overwritten; not with --check",
    )


def check_extract_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the options do not fit together."""
    check_rank_param(args, parser)
    if args.check and args.csv is not None:
        parser.error(
            "--csv cannot be used with --check: the table needs the weights, and --check reads "
            "the headers only. Remove --check to extract and get the table, or remove --csv"
        )
