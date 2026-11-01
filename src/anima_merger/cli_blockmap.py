"""The `anima-merger blockmap` command: run the block maps, write the tables, print the summary.

Imported by `cli` only when the command is used, because the block map code loads torch.

Order of the run: labels, destinations (so a bad `--out` fails before minutes of work), scan and
maps, hashes, groups, then the four files in a fixed order with `info.json` last, so that an
`info.json` on disk means the set is complete. Nothing is overwritten and `--out` is never
created.
"""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_CANCELLED,
    EXIT_OK,
    clear_progress,
    print_error,
    progress_for,
)
from anima_merger.cli_blockmap_format import summary_lines
from anima_merger.cli_format import safe_text
from anima_merger.core.blockmap import (
    BlockMapResult,
    GroupsReport,
    HashError,
    LabelsError,
    LoraLabels,
    block_map_paths,
    group_maps,
    hash_files,
    info_document,
    protected_files,
    read_labels,
    write_file_table,
    write_group_table,
    write_info,
    write_skipped_table,
)
from anima_merger.core.inspect import InspectPathError
from anima_merger.core.jobs import Cancelled
from anima_merger.core.messages import message
from anima_merger.core.safe_write import SafeWriteError, check_destination

FILES_NAME = "files.csv"
GROUPS_NAME = "groups.csv"
SKIPPED_NAME = "skipped.csv"
INFO_NAME = "info.json"
OUTPUT_NAMES = (FILES_NAME, GROUPS_NAME, SKIPPED_NAME, INFO_NAME)  # the order they are written
_SUFFIXES = {name: Path(name).suffix for name in OUTPUT_NAMES}

_WRITTEN_HINT = (
    "They stay on disk, and the set is incomplete because {last} is missing: "
    "delete them or write to another folder"
)


def _check_out_dir(out_dir: Path) -> None:
    """The folder exists and none of the four outputs does; nothing is created."""
    folder = Path(os.path.abspath(out_dir))
    if not folder.is_dir():
        raise SafeWriteError(
            message(
                folder,
                "the --out folder does not exist or is not a folder",
                "Create the folder first or choose another one",
            )
        )
    for name in OUTPUT_NAMES:
        target = folder / name
        if os.path.lexists(target):  # a link or a broken link counts as existing
            raise SafeWriteError(
                message(
                    target,
                    "the file already exists, and results are never written over existing files",
                    "Choose another folder with --out, or move the old files away",
                )
            )
        check_destination(target, overwrite=False, suffix=_SUFFIXES[name])


def _failure_text(error: Exception, written: Sequence[str]) -> str:
    if not written:
        return str(error)
    hint = _WRITTEN_HINT.format(last=INFO_NAME)
    return f"{str(error).rstrip('.')}. Already written: {', '.join(written)}. {hint}."


def _cancel_text(out_dir: Path | None, written: Sequence[str]) -> str:
    if out_dir is None:
        return "Block map cancelled."
    if not written:
        return "Block map cancelled; no output file was written."
    if len(written) == len(OUTPUT_NAMES):
        return (
            f"Block map cancelled; all the output files were already written to "
            f"{safe_text(str(out_dir))}."
        )
    return (
        f"Block map cancelled; already written: {', '.join(written)}. "
        f"The set is incomplete because {INFO_NAME} is missing."
    )


def _map_and_hash(
    args: argparse.Namespace,
) -> tuple[BlockMapResult, dict[Path, str] | None]:
    try:
        result = block_map_paths(
            args.paths,
            recursive=not args.no_recursive,
            progress=progress_for(sys.stderr, "map"),
        )
    finally:
        clear_progress(sys.stderr)
    if not args.hash:
        return result, None
    try:
        hashes = hash_files(
            [m.path for m in result.maps], progress=progress_for(sys.stderr, "hash")
        )
    finally:
        clear_progress(sys.stderr)
    return result, hashes


def _write_steps(
    args: argparse.Namespace,
    result: BlockMapResult,
    report: GroupsReport,
    labels: LoraLabels | None,
    hashes: dict[Path, str] | None,
) -> list[tuple[str, Callable[[], Path]]]:
    out = Path(os.path.abspath(args.out))
    protected = protected_files(result, labels)
    document = info_document(
        result,
        report,
        labels,
        inputs=args.paths,
        recursive=not args.no_recursive,
        hashed=args.hash,
    )
    return [
        (
            FILES_NAME,
            lambda: write_file_table(
                result.maps, out / FILES_NAME, labels=labels, hashes=hashes, protected=protected
            ),
        ),
        (GROUPS_NAME, lambda: write_group_table(report, out / GROUPS_NAME, protected=protected)),
        (
            SKIPPED_NAME,
            lambda: write_skipped_table(result.skipped, out / SKIPPED_NAME, protected=protected),
        ),
        (INFO_NAME, lambda: write_info(document, out / INFO_NAME, protected=protected)),
    ]


def run_blockmap(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    written: list[str] = []  # names of the outputs on disk, in the order written
    try:
        labels = None if args.labels is None else read_labels(args.labels)
        if args.out is not None:  # fail before the scan, not after minutes of work
            _check_out_dir(args.out)
        result, hashes = _map_and_hash(args)
        report = group_maps(result.maps, labels)
        if args.out is not None:
            for name, write in _write_steps(args, result, report, labels, hashes):
                write()
                written.append(name)
        out_dir = None if args.out is None else Path(os.path.abspath(args.out))
        print("\n".join(summary_lines(result, report, out_dir)))
        sys.stdout.flush()  # a closed pipe is found here, not at interpreter exit
    except (KeyboardInterrupt, Cancelled):
        print(_cancel_text(args.out, written), file=sys.stderr)
        return EXIT_CANCELLED
    except (InspectPathError, LabelsError, HashError, SafeWriteError) as exc:
        print_error(_failure_text(exc, written))
        return EXIT_BAD_INPUT
    return EXIT_OK
