"""The argument parsers of the operation commands: `merge`, `convert`, `remap`, `recipe`,
`analyze` and `compare`.

Only argparse and the pure registries are imported here, so building the parsers (and `--help`)
stays instant and never loads torch. The names of the precisions, LoRA formats and new-blocks
modes are written here because their enums live in modules that need torch; a unit test checks
that they match. The usage rules that need more than one option are in `cli_merge_usage`.
"""

import argparse
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from anima_merger.cli_bake_help import BAKE_EXIT_CODES, bake_description
from anima_merger.cli_blocks_help import BLOCKS_EXIT_CODES, BLOCKS_SUMMARY, blocks_description
from anima_merger.cli_blocks_parser import add_blocks_options, check_blocks_args
from anima_merger.cli_compat_epochs_args import add_epochs_option, check_epochs_args
from anima_merger.cli_compat_fix_help import COMPAT_FIX_EXIT_CODES, compat_fix_description
from anima_merger.cli_compat_fix_parser import add_compat_fix_files, add_compat_fix_options
from anima_merger.cli_compat_help import compat_description, compat_exit_codes
from anima_merger.cli_events import active_sink
from anima_merger.cli_explore_help import EXPLORE_EXIT_CODES, EXPLORE_SUMMARY, explore_description
from anima_merger.cli_explore_parser import add_explore_options, check_explore_args
from anima_merger.cli_extract_help import EXTRACT_EXIT_CODES, extract_description
from anima_merger.cli_extract_parser import add_extract_options, check_extract_args
from anima_merger.cli_format import safe_text
from anima_merger.cli_generate_help import (
    GENERATE_EXIT_CODES,
    GENERATE_SUMMARY,
    generate_description,
)
from anima_merger.cli_generate_parser import add_generate_options, check_generate_args
from anima_merger.cli_grid_help import GRID_EXIT_CODES, GRID_SUMMARY, grid_description
from anima_merger.cli_grid_parser import add_grid_options, check_grid_args
from anima_merger.cli_heatmap_option import add_heatmap_option
from anima_merger.cli_help import (
    CONVERT_EXIT_CODES,
    MERGE_EXIT_CODES,
    RECIPE_DESCRIPTION,
    RECIPE_EXIT_CODES,
    REMAP_EXIT_CODES,
    convert_description,
    merge_description,
    remap_description,
)
from anima_merger.cli_help_analysis import (
    ANALYZE_EXIT_CODES,
    COMPARE_EXIT_CODES,
    analyze_description,
    compare_description,
)
from anima_merger.cli_history_help import RECORDED_COMMANDS
from anima_merger.cli_history_parser import add_history_parser
from anima_merger.cli_library_parser import add_library_parser
from anima_merger.cli_license_parser import add_license_parser
from anima_merger.cli_lora_groups import (
    COMPAT_TEXTS,
    MERGE_TEXTS,
    add_lora_options,
    lora_groups,
    refuse_loose_options,
)
from anima_merger.cli_lora_merge_help import LORA_MERGE_EXIT_CODES, lora_merge_description
from anima_merger.cli_lora_merge_parser import add_merge_options, check_mode_and_rank
from anima_merger.cli_lora_resize_help import LORA_RESIZE_EXIT_CODES, lora_resize_description
from anima_merger.cli_lora_resize_parser import add_resize_options, check_resize_args
from anima_merger.cli_merge_options import add_method_and_weights, add_new_blocks
from anima_merger.cli_merge_usage import check_merge_args
from anima_merger.cli_models_help import (
    MODELS_DESCRIPTION,
    MODELS_EXIT_CODES,
    MODELS_SUMMARY,
)
from anima_merger.cli_setup_format import SETUP_DESCRIPTION, SETUP_EXIT_CODES, SETUP_SUMMARY
from anima_merger.core.arch import PREFIXES

if TYPE_CHECKING:
    from _typeshed import SupportsWrite

PRECISIONS = ("fp32", "bf16", "fp16", "fp8")
KEEP_PRECISION = "keep"
LORA_FORMATS = ("kohya", "peft")


class SafeArgumentParser(argparse.ArgumentParser):
    """An ArgumentParser whose usage errors are safe to show, and that takes no abbreviations.

    argparse quotes what the user typed in its errors (`unrecognized arguments: ...`) as it is,
    so a control or bidi character would reach the terminal; `error` escapes it with `safe_text`.
    `--summary` for `--summary-only` is refused (`allow_abbrev=False`): a typo that happens to
    be a prefix must not silently run another option. Sub-parsers made by `add_subparsers` are
    of this class too.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)

    def error(self, message: str) -> NoReturn:
        super().error(safe_text(message))

    def _print_message(self, message: str, file: "SupportsWrite[str] | None" = None) -> None:
        sink = active_sink()
        if sink is None:
            super()._print_message(message, file)
        elif message:  # help and version go to stdout, usage and errors to stderr
            sink.text("out" if file is sys.stdout else "err", message)


type _Commands = "argparse._SubParsersAction[SafeArgumentParser]"
_OUT_HELP = (
    "the new file to write; it must end in .safetensors and must not exist (nothing is ever "
    "overwritten). The folder must exist"
)


def _command(
    commands: _Commands, name: str, summary: str, description: str, exit_codes: str
) -> argparse.ArgumentParser:
    return commands.add_parser(
        name,
        help=summary,
        description=description,
        epilog=exit_codes,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )


def _add_merge_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "merge",
        "merge two or more checkpoints, with weights per block",
        merge_description(),
        MERGE_EXIT_CODES,
    )
    parser.add_argument(
        "models",
        nargs="+",
        type=Path,
        metavar="MODEL",
        help="the checkpoints in the order of their roles: A first (the largest one), then B, "
        "then C or the others, as the method says",
    )
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=_OUT_HELP)
    add_method_and_weights(parser)
    parser.add_argument(
        "--precision",
        default=KEEP_PRECISION,
        choices=(KEEP_PRECISION, *PRECISIONS),
        help="the type the result is stored in; keep (default) leaves each tensor as stored in A. "
        "fp8 loses detail and its effect on images is unverified",
    )
    parser.add_argument(
        "--keep-prefix",
        action="store_true",
        help="keep the key prefix of A instead of writing net.",
    )
    add_new_blocks(parser)
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="do not compute the SHA-256 of the sources (faster; the recipe then has no hashes)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the checks and print what was understood and found, then stop: nothing is "
        "created. --out is still required so that destination problems are reported too",
    )
    return parser


def _add_bake_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "bake",
        "apply one or more LoRAs into a checkpoint, with weights per block",
        bake_description(),
        BAKE_EXIT_CODES,
    )
    parser.add_argument(
        "checkpoint",
        type=Path,
        metavar="CHECKPOINT",
        help="the checkpoint to bake into (only read)",
    )
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=_OUT_HELP)
    add_lora_options(parser)
    parser.add_argument(
        "--precision",
        default=KEEP_PRECISION,
        choices=(KEEP_PRECISION, *PRECISIONS),
        help="the type the result is stored in; keep (default) leaves each tensor as stored in "
        "the checkpoint. bf16 and fp16 round the update (the summary says how much is lost); "
        "fp8 loses detail and its effect on images is unverified",
    )
    parser.add_argument(
        "--keep-prefix",
        action="store_true",
        help="keep the key prefix of the checkpoint instead of writing net.",
    )
    parser.add_argument(
        "--no-hash",
        action="store_true",
        help="do not compute the SHA-256 of the sources (faster; the recipe then has no hashes)",
    )
    parser.add_argument(
        "--te-dir",
        type=Path,
        metavar="DIR",
        help="an existing folder where the text encoder part of each LoRA is saved as "
        "NAME-te.safetensors (the checkpoint cannot hold it); the strength is not applied to it",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="run the checks and print what was understood and found, and the disk space "
        "needed, then stop: nothing is created. --out is still required",
    )
    return parser


def _add_lora_merge_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "lora-merge",
        "merge several LoRAs into one LoRA, with a strength and weights per block for each",
        lora_merge_description(),
        LORA_MERGE_EXIT_CODES,
    )
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=_OUT_HELP)
    add_lora_options(parser, MERGE_TEXTS)
    add_merge_options(parser, KEEP_PRECISION, LORA_FORMATS)
    return parser


def _add_lora_resize_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "lora-resize",
        "lower the rank of a LoRA to get a smaller file, with a fixed or an adaptive rank",
        lora_resize_description(),
        LORA_RESIZE_EXIT_CODES,
    )
    parser.add_argument("lora", type=Path, metavar="LORA", help="the LoRA to resize (only read)")
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=_OUT_HELP)
    add_resize_options(parser, KEEP_PRECISION, LORA_FORMATS)
    return parser


def _add_extract_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "extract",
        "extract a LoRA from the difference between a base checkpoint and a tuned one",
        extract_description(),
        EXTRACT_EXIT_CODES,
    )
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=_OUT_HELP)
    add_extract_options(parser, KEEP_PRECISION, LORA_FORMATS)
    return parser


def _add_convert_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "convert",
        "change the precision, the LoRA format or the prefix of a file",
        convert_description(),
        CONVERT_EXIT_CODES,
    )
    parser.add_argument(
        "file", type=Path, metavar="FILE", help="the checkpoint or LoRA to convert (only read)"
    )
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=_OUT_HELP)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--precision",
        choices=PRECISIONS,
        help="rewrite the float tensors in this type; fp8 only for checkpoints, and it loses "
        "detail",
    )
    target.add_argument(
        "--format",
        choices=LORA_FORMATS,
        help="convert a LoRA to this format (kohya or peft), with the same effect",
    )
    target.add_argument(
        "--prefix",
        choices=PREFIXES,
        help="rename the keys of a checkpoint to this prefix; only names change",
    )
    return parser


def _add_remap_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "remap",
        "move a LoRA to a larger generation (more blocks)",
        remap_description(),
        REMAP_EXIT_CODES,
    )
    parser.add_argument("file", type=Path, metavar="LORA", help="the LoRA to remap (only read)")
    parser.add_argument("--out", type=Path, required=True, metavar="FILE", help=_OUT_HELP)
    parser.add_argument(
        "--blocks",
        type=int,
        required=True,
        metavar="N",
        help="the generation to go to, as a number of blocks (28, 40 or 52); larger than the "
        "source",
    )
    parser.add_argument(
        "--source-blocks",
        type=int,
        metavar="N",
        help="the generation the LoRA was made for, if you know it; it overrides the stamp and "
        "the guess. Without it the minimum that holds the blocks of the file is used",
    )
    return parser


def _add_recipe_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "recipe",
        "show the recipe stored in a merged file",
        RECIPE_DESCRIPTION,
        RECIPE_EXIT_CODES,
    )
    parser.add_argument(
        "file", type=Path, metavar="FILE", help="a .safetensors file made by this app"
    )
    return parser


def _add_export_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json",
        type=Path,
        metavar="FILE",
        help="also write the result as a JSON file (a new file ending in .json; never "
        "overwritten; schema_version 1, no date)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        metavar="FILE",
        help="also write the result as a CSV table (a new file ending in .csv; never overwritten)",
    )


def _add_analyze_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "analyze",
        "report what a checkpoint or LoRA is: metadata, integrity, norms, rank, tags",
        analyze_description(),
        ANALYZE_EXIT_CODES,
    )
    parser.add_argument(
        "file", type=Path, metavar="FILE", help="the checkpoint or LoRA to analyze (only read)"
    )
    parser.add_argument(
        "--header-only",
        action="store_true",
        help="do not read the weights: instant, but no integrity check and no norms",
    )
    parser.add_argument(
        "--source-blocks",
        type=int,
        metavar="N",
        help="LoRAs only: the generation the LoRA was made for (28, 40 or 52 blocks), if you know "
        "it; it overrides the stamp of the file and the guess",
    )
    _add_export_options(parser)
    add_heatmap_option(parser)
    return parser


def _add_compare_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "compare",
        "show how far apart two checkpoints are, block by block",
        compare_description(),
        COMPARE_EXIT_CODES,
    )
    parser.add_argument("a", type=Path, metavar="A", help="the first checkpoint (only read)")
    parser.add_argument("b", type=Path, metavar="B", help="the second checkpoint (only read)")
    _add_export_options(parser)
    add_heatmap_option(parser)
    return parser


def _add_compat_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "compat",
        "check what happens when 2 to 8 LoRAs are used together, from their weights alone",
        compat_description(),
        compat_exit_codes(),
    )
    add_lora_options(parser, COMPAT_TEXTS, with_epochs=True)
    add_epochs_option(parser)
    parser.add_argument(
        "--base",
        type=Path,
        metavar="CKPT",
        help="an Anima checkpoint of the generation of the LoRAs (only read): also say how much "
        "the sum of the updates changes the weights it touches",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="print the map of the blocks of every pair, not only of the worst one",
    )
    _add_export_options(parser)
    add_heatmap_option(parser)
    return parser


def _add_compat_fix_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands,
        "compat-fix",
        "fix the conflict between two LoRAs: write one again without what it has in common "
        "with the other",
        compat_fix_description(),
        COMPAT_FIX_EXIT_CODES,
    )
    add_compat_fix_files(parser, _OUT_HELP)
    add_compat_fix_options(parser, KEEP_PRECISION)
    return parser


def _add_setup_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(commands, "setup", SETUP_SUMMARY, SETUP_DESCRIPTION, SETUP_EXIT_CODES)
    parser.add_argument(
        "--check",
        action="store_true",
        help="show where the settings and the data are and which steps are missing; "
        "install nothing",
    )
    parser.add_argument(
        "--reinstall-app",
        action="store_true",
        help="install the copy of the app again even at the same version (for a changed "
        "source folder)",
    )
    parser.add_argument(
        "--data-dir",
        metavar="DIR",
        help="use DIR as the data folder and save it in the settings file",
    )
    return parser


def _add_models_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(commands, "models", MODELS_SUMMARY, MODELS_DESCRIPTION, MODELS_EXIT_CODES)
    actions = parser.add_subparsers(dest="action", metavar="ACTION")
    link = actions.add_parser("link", help="check a file you have and remember it as a model")
    link.add_argument("name", metavar="NAME", help="the model: text_encoder or vae")
    link.add_argument("file", metavar="FILE", help="the .safetensors file of that model")
    unlink = actions.add_parser("unlink", help="forget the link of a model (the file stays)")
    unlink.add_argument("name", metavar="NAME", help="the model: text_encoder or vae")
    actions.add_parser("verify", help="read the linked files again and check their content")
    download = actions.add_parser("download", help="download a model you do not have")
    download.add_argument("name", metavar="NAME", help="the model: text_encoder or vae")
    return parser


def _add_generate_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands, "generate", GENERATE_SUMMARY, generate_description(), GENERATE_EXIT_CODES
    )
    add_generate_options(parser)
    return parser


def _add_grid_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(commands, "grid", GRID_SUMMARY, grid_description(), GRID_EXIT_CODES)
    add_grid_options(parser)
    return parser


def _add_blocks_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(commands, "blocks", BLOCKS_SUMMARY, blocks_description(), BLOCKS_EXIT_CODES)
    add_blocks_options(parser)
    return parser


def _add_explore_parser(commands: _Commands) -> argparse.ArgumentParser:
    parser = _command(
        commands, "explore", EXPLORE_SUMMARY, explore_description(), EXPLORE_EXIT_CODES
    )
    add_explore_options(parser)
    return parser


def add_operation_parsers(commands: _Commands) -> dict[str, argparse.ArgumentParser]:
    """Add the commands; the parsers are returned by name for the usage checks."""
    return {
        "merge": _add_merge_parser(commands),
        "bake": _add_bake_parser(commands),
        "lora-merge": _add_lora_merge_parser(commands),
        "lora-resize": _add_lora_resize_parser(commands),
        "extract": _add_extract_parser(commands),
        "convert": _add_convert_parser(commands),
        "remap": _add_remap_parser(commands),
        "recipe": _add_recipe_parser(commands),
        "compat": _add_compat_parser(commands),
        "compat-fix": _add_compat_fix_parser(commands),
        "analyze": _add_analyze_parser(commands),
        "compare": _add_compare_parser(commands),
        "setup": _add_setup_parser(commands),
        "license": add_license_parser(commands),
        "models": _add_models_parser(commands),
        "library": add_library_parser(commands),
        "generate": _add_generate_parser(commands),
        "grid": _add_grid_parser(commands),
        "blocks": _add_blocks_parser(commands),
        "explore": _add_explore_parser(commands),
        "history": add_history_parser(commands, tuple(sorted(RECORDED_COMMANDS))),
    }


def check_operation_args(
    args: argparse.Namespace, parsers: dict[str, argparse.ArgumentParser]
) -> None:
    """Exit with a usage error when options of the command do not fit together."""
    if args.command == "merge":
        check_merge_args(args, parsers["merge"])
    if args.command == "bake":
        lora_groups(args, parsers["bake"])
    if args.command == "lora-merge":
        lora_groups(args, parsers["lora-merge"], MERGE_TEXTS)
        check_mode_and_rank(args, parsers["lora-merge"])
    if args.command == "compat":
        check_epochs_args(args, parsers["compat"])
        if args.epochs is None:
            refuse_loose_options(args, parsers["compat"])
            lora_groups(args, parsers["compat"], COMPAT_TEXTS)
    if args.command == "lora-resize":
        check_resize_args(args, parsers["lora-resize"])
    if args.command == "extract":
        check_extract_args(args, parsers["extract"])
    if args.command == "generate":
        check_generate_args(args, parsers["generate"])
    if args.command == "grid":
        check_grid_args(args, parsers["grid"])
    if args.command == "blocks":
        check_blocks_args(args, parsers["blocks"])
    if args.command == "explore":
        check_explore_args(args, parsers["explore"])
