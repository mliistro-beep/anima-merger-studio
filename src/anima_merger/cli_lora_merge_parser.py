"""The arguments of `lora-merge` besides the per-LoRA groups (those are in `cli_lora_groups`).

The mode, the rank, the output options and the usage rules that need more than one of them. Only
argparse and light modules are imported: building this parser never loads torch or pydantic. The
names of the modes are written here because their enums live in a module that needs pydantic; a
unit test checks that they match. A usage error ends with exit code 2.
"""

import argparse

from anima_merger.core.lora_format import MAX_LORA_RANK

MERGE_MODES = ("concat", "svd")
METADATA_MODES = ("merged", "minimal", "first", "all")
LORA_PRECISIONS = ("fp32", "bf16", "fp16")  # no fp8: the values of a LoRA are too small for it


def _rank(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if not 1 <= value <= MAX_LORA_RANK:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a rank a LoRA can hold. Use a whole number from 1 to "
            f"{MAX_LORA_RANK}, for example 32"
        )
    return value


def add_merge_options(
    parser: argparse.ArgumentParser, keep: str, lora_formats: tuple[str, ...]
) -> None:
    """Add the options of the output of `lora-merge`; `keep` is the word for keeping the type."""
    parser.add_argument(
        "--mode",
        default="concat",
        choices=MERGE_MODES,
        help="how the LoRAs are combined: concat (default) puts their ranks side by side and "
        "loses nothing; svd reduces the sum to --rank and loses the smaller parts",
    )
    parser.add_argument(
        "--rank",
        type=_rank,
        metavar="N",
        help=f"the rank of the merged LoRA, from 1 to {MAX_LORA_RANK}; only with --mode svd, "
        "where it is required",
    )
    parser.add_argument(
        "--no-te",
        action="store_true",
        help="leave the text encoder part (lora_te_* modules) of the LoRAs out of the result",
    )
    parser.add_argument(
        "--metadata",
        default="merged",
        choices=METADATA_MODES,
        help="what the metadata of the result holds besides the recipe: merged (default), "
        "minimal, first or all; the details are above",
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
        "the first LoRA. There is no fp8: the values of a LoRA are too small for it",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="do not compute the SHA-256 of the sources (faster; the recipe then has no hashes)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the checks and print what was understood and found, and the disk space "
        "needed, then stop: nothing is created. --out is still required",
    )


def check_mode_and_rank(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when --rank and --mode do not fit together."""
    if args.mode == "concat" and args.rank is not None:
        parser.error(
            "--rank only applies with --mode svd: the concat mode keeps all the ranks side by "
            "side. Add --mode svd to reduce the merged LoRA to that rank, or remove --rank"
        )
    if args.mode == "svd" and args.rank is None:
        parser.error(
            f"--mode svd needs --rank N, the rank of the merged LoRA (from 1 to "
            f"{MAX_LORA_RANK}, for example --rank 32). Add it, or use the default concat mode"
        )
