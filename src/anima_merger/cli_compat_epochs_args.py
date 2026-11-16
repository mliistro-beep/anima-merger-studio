"""The command line of `compat --epochs`: the option and the usage rules (exit code 2).

`--epochs PATH [PATH ...]` is an alternative to `--lora`: either ONE folder that holds the epochs
of one training, or 2 to 30 epoch files. `--strength`, `--weights` and `--source-blocks` given
once (before or after `--epochs`, with no `--lora` in the command) apply to every epoch
(`cli_lora_groups.EpochOptions`). The limits are written here and a test compares them with the
core, which needs torch: only argparse and the standard library are imported, so building the
parsers never loads torch.
"""

import argparse
from pathlib import Path

from anima_merger.cli_lora_groups import (
    EPOCH_OPTIONS_DEST,
    GROUPS_DEST,
    OPTION_OF_FIELD,
    EpochOptions,
)

EPOCHS_MIN = 2
EPOCHS_MAX = 30
MISSING_SHOWN = 3  # missing paths named in the message; the rest is counted
EPOCH_FOLDER_LIMIT = 200  # files of a folder of one training (MAX_FOLDER_FILES of the core)

EPOCHS_HELP = (
    "compare the epochs of ONE LoRA instead of checking LoRAs against each other: give one "
    f"folder that holds the epochs of the training (up to {EPOCH_FOLDER_LIMIT} files, sub-folders "
    f"are not entered) or {EPOCHS_MIN} to {EPOCHS_MAX} epoch files (only read). "
    "--strength, --weights and --source-blocks, given once, apply to every epoch. Not "
    "together with --lora or --all-pairs"
)


def add_epochs_option(parser: argparse.ArgumentParser) -> None:
    """Add `--epochs` to the parser of `compat`."""
    parser.add_argument(
        "--epochs",
        nargs="+",
        type=Path,
        default=None,
        metavar="PATH",
        help=EPOCHS_HELP,
    )
    parser.set_defaults(**{EPOCH_OPTIONS_DEST: EpochOptions()})


def _is_missing(path: Path) -> bool:
    """True when nothing exists at `path` (any other trouble is left to the reading)."""
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return True
    except OSError:
        return False
    return False


def _missing_error(missing: list[Path]) -> str:
    shown = ", ".join(f"'{path}'" for path in missing[:MISSING_SHOWN])
    more = len(missing) - MISSING_SHOWN
    if more > 0:
        shown += f" and {more} more"
    verb, what = ("was", "path") if len(missing) == 1 else ("were", "paths")
    return (
        f"{shown} {verb} not found. Check the {what}: --epochs takes one folder that holds the "
        f"epochs, or {EPOCHS_MIN} to {EPOCHS_MAX} epoch files"
    )


def _paths_error(paths: list[Path]) -> str | None:
    """What is wrong with the paths given to `--epochs`, or None."""
    count = len(paths)
    missing = [path for path in paths if _is_missing(path)]
    if missing:
        return _missing_error(missing)
    folders = sum(1 for path in paths if path.is_dir())
    if folders > 1:
        return (
            f"--epochs was given {folders} folders, but it takes one folder or the epoch files "
            "themselves. Give one folder that holds the epochs of one training, or give the files"
        )
    if folders == 1 and count > 1:
        return (
            "--epochs was given a folder together with files. Give either one folder that "
            "holds the epochs, or the epoch files themselves, not both"
        )
    if count == 1 and folders == 0:
        return (
            f"--epochs was given one file, but an epoch comparison needs at least {EPOCHS_MIN} "
            "epochs. Give the folder that holds the epochs of the training, or "
            f"{EPOCHS_MIN} to {EPOCHS_MAX} epoch files"
        )
    if count > EPOCHS_MAX:
        return (
            f"--epochs was given {count} files, but an epoch comparison takes at most "
            f"{EPOCHS_MAX}. Give fewer files (every second or third epoch is enough to see the "
            "trend)"
        )
    return None


def check_epochs_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when `--epochs` does not fit with the other options; does
    nothing when `--epochs` was not given. Call it before the checks of `--lora`."""
    if args.epochs is None:
        return
    if getattr(args, GROUPS_DEST):
        parser.error(
            "--epochs and --lora cannot be used together: --lora checks 2 to 8 different LoRAs "
            "against each other, while --epochs compares the epochs of one LoRA with each "
            "other. Use one or the other"
        )
    if args.all_pairs:
        parser.error(
            "--all-pairs does not apply to --epochs: the epochs are compared with the previous "
            "and with the final epoch, not in pairs. Remove --all-pairs"
        )
    if args.heatmap:
        parser.error(
            "--heatmap does not apply to --epochs: the map shows the blocks of LoRAs checked "
            "against each other, not the trend over epochs. Remove --heatmap"
        )
    repeated: EpochOptions = getattr(args, EPOCH_OPTIONS_DEST)
    for field in repeated.repeated:
        parser.error(
            f"{OPTION_OF_FIELD[field]} was given twice. With --epochs it applies to every "
            "epoch: give it once"
        )
    problem = _paths_error(args.epochs)
    if problem is not None:
        parser.error(problem)
