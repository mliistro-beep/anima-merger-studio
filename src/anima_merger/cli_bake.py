"""The `anima-merger bake` command: apply LoRAs into a checkpoint and write a new checkpoint.

Imported by `cli` only when the command is used: the bake needs torch.

Order of the run: read the headers, build the request, print what was understood, run the checks
and print what they found, plan the text encoder files, check the disk space, then bake. A finding
that is an error stops the run with exit code 1; warnings are printed with their reliability label
and the work goes on. The text encoder files (`--te-dir`) are written before the checkpoint,
because they are small and the checkpoint is the long job. If the bake fails or is cancelled
before the checkpoint was published they are removed again (only the files this run made), so
nothing is left; if it fails after the checkpoint was published, the checkpoint and the text
encoder files stay and the message says exactly that. A published checkpoint is never deleted.
"""

import argparse
import contextlib
import os
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_OK,
    clear_progress,
    print_error,
    print_lines,
)
from anima_merger.cli_bake_format import (
    bake_finding_text,
    check_summary,
    cleanup_lines,
    result_lines,
    space_line,
    te_plan_lines,
    understood_lines,
)
from anima_merger.cli_bake_parser import GROUPS_DEST, LoraGroup
from anima_merger.cli_merge_usage import DEFAULT_GLOBAL_WEIGHT
from anima_merger.cli_op_format import warning_lines
from anima_merger.cli_parsers import KEEP_PRECISION
from anima_merger.cli_run import byte_progress, failure_text, guarded, size_of
from anima_merger.core.arch import ArchProfile, detect_anima
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.core.lora_apply import BakeRequest, LoraEntry, bake_loras, check_bake
from anima_merger.core.lora_apply_plan import build_bake_plan
from anima_merger.core.lora_apply_prepare import Prepared, prepare
from anima_merger.core.lora_te_plan import TePart, plan_te_parts
from anima_merger.core.lora_te_split import WrittenFile, remove_written, write_te_parts
from anima_merger.core.merge_request import DEFAULT_OUTPUT_PREFIX
from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import SafetyReport
from anima_merger.core.weights_text import parse_weights

DEFAULT_STRENGTH = 1.0
_DISK_FULL = "not enough free disk space"


class BakeInputError(AnimaMergerError):
    """One of the LoRAs of the command line could not be read or understood."""


def _entry(number: int, group: LoraGroup, profile: ArchProfile) -> LoraEntry:
    """The request entry of a group; any failure is said with the position and name of the LoRA."""
    try:
        weights = DEFAULT_GLOBAL_WEIGHT if group.weights is None else group.weights
        return LoraEntry(
            read_header(group.path),
            DEFAULT_STRENGTH if group.strength is None else group.strength,
            parse_weights(profile, weights),
            group.source_blocks,
        )
    except (AnimaMergerError, OSError) as exc:
        raise BakeInputError(f"LoRA {number} ({group.path.name}): {failure_text(exc)}") from exc


def _request(args: argparse.Namespace) -> BakeRequest:
    checkpoint = read_header(args.checkpoint)
    profile = detect_anima(checkpoint).profile
    groups: tuple[LoraGroup, ...] = getattr(args, GROUPS_DEST)
    entries = tuple(_entry(n, group, profile) for n, group in enumerate(groups, start=1))
    return BakeRequest(
        checkpoint,
        entries,
        precision=None if args.precision == KEEP_PRECISION else Precision(args.precision),
        output_prefix=None if args.keep_prefix else DEFAULT_OUTPUT_PREFIX,
        hash_sources=not args.no_hash,
    )


def _report_findings(report: SafetyReport, *, saving_te: bool) -> None:
    """Warnings on the output, errors on the error stream, each with its reliability label."""
    print_lines(f"warning: {bake_finding_text(f, saving_te=saving_te)}" for f in report.warnings)
    for finding in report.errors:
        print_error(bake_finding_text(finding, saving_te=saving_te))


def free_space(folder: Path) -> tuple[int, int]:
    """(device id, free bytes) of the file system of the existing `folder`."""
    return os.stat(folder).st_dev, shutil.disk_usage(folder).free


def _space(result_bytes: int, dest: Path, parts: Sequence[TePart]) -> tuple[list[str], list[str]]:
    """The disk space lines and the errors: the result and the text encoder files together on
    one disk, or each on its own when the folders are on different disks."""
    needs = [("the result", result_bytes, dest.parent)]
    if parts:
        needs.append(
            ("the text encoder files", sum(p.data_bytes for p in parts), parts[0].dest.parent)
        )
    by_disk: dict[int, tuple[list[str], int, int, Path]] = {}
    for what, size, folder in needs:
        device, free = free_space(folder)
        names, total, _, first = by_disk.get(device, ([], 0, free, folder))
        by_disk[device] = ([*names, what], total + size, free, first)
    lines: list[str] = []
    errors: list[str] = []
    for names, total, free, folder in by_disk.values():
        what = " and ".join(names)
        lines.append(space_line(total, free, folder, what))
        if free < total:
            errors.append(
                f"{_DISK_FULL} in {folder} for {what}. Free some space or choose another folder"
            )
    return lines, errors


def _report_failure(dest: Path, written: Sequence[WrittenFile]) -> None:
    """After a failure: remove the text encoder files unless the checkpoint is published, then
    say what is on disk. The removal is finished first; a closed pipe while reporting never
    replaces the original error."""
    published = os.path.lexists(dest)
    removal = None if published else remove_written(written)
    with contextlib.suppress(BrokenPipeError):
        print_lines(cleanup_lines(dest, written, removal), stderr=True)


def _bake_job(
    request: BakeRequest, dest: Path, parts: tuple[TePart, ...], report: SafetyReport
) -> None:
    written = write_te_parts(parts, protected=[dest]) if parts else ()
    try:
        result = bake_loras(request, dest, protected=[], progress=byte_progress(sys.stderr, "bake"))
    except BaseException:
        _report_failure(dest, written)
        raise
    finally:
        clear_progress(sys.stderr)
    already_shown = {finding.message for finding in report.warnings}
    late = [w for w in result.warnings if w not in already_shown]
    print_lines(warning_lines(late))
    warned = bool(report.warnings or late)
    print_lines(
        result_lines(result, size_of(result.path), [w.path for w in written], warned=warned)
    )


def _bake(args: argparse.Namespace) -> int:
    request = _request(args)
    dest = Path(os.path.abspath(args.out))
    prepared = prepare(request)
    print_lines(understood_lines(request, prepared, dest, args.te_dir))
    report = check_bake(request, dest)
    _report_findings(report, saving_te=args.te_dir is not None)
    if report.has_errors:
        return _stop(args.check, len(report.errors), len(report.warnings))
    parts = _plan_parts(args, prepared, dest)
    lines, problems = _space(build_bake_plan(request, prepared).data_bytes, dest, parts)
    print_lines(lines)
    for problem in problems:
        print_error(problem)
    if args.check or problems:
        return _stop(args.check, len(problems), len(report.warnings))
    _bake_job(request, dest, parts, report)
    return EXIT_OK


def _plan_parts(args: argparse.Namespace, prepared: Prepared, dest: Path) -> tuple[TePart, ...]:
    if args.te_dir is None:
        return ()
    headers = [item.entry.header for item in prepared.loras]
    parts = plan_te_parts(headers, args.te_dir, protected=[dest])
    print_lines(te_plan_lines(parts))
    return parts


def _stop(check: bool, errors: int, warnings: int) -> int:
    """End the run on errors: the `--check` summary, or the sentence that nothing was started."""
    if check:
        print_lines([check_summary(errors, warnings)])
    else:
        print_error("the bake was not started because of the errors above. Nothing was created")
    return EXIT_BAD_INPUT if errors else EXIT_OK


def run_bake(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _bake(args), cancelled="Bake cancelled.")
