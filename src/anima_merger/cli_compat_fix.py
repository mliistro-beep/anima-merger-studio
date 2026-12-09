"""The `anima-merger compat-fix` command: fix the conflict between two LoRAs.

Imported by `cli` only when the command is used: the fix needs torch.

A real run is ONE pass over the factors, so it does not run the check first. Order: check the
destination of `--json` (a refused name stops the run before any work), read the two headers and
recognize the LoRAs, print what was understood, check the disk space against the EXACT size of the
file, worked out from the headers only (`estimate_compat_fix_bytes`: no factor is read), then run
the fix and print the report. The core raises its errors before anything is created and
writes to a `*.partial` file renamed when the job is complete, so a failure or Ctrl+C leaves
nothing, and the sources are never overwritten. `--check` computes everything with
`check_compat_fix`, prints the same report with the exact size and creates no LoRA. The JSON is
written after the LoRA; if that fails the LoRA stays and the message says so. Once the LoRA is
written, Ctrl+C (exit code 130) or a closed pipe (141) while the report is printed or the JSON
written say that the LoRA is complete and whether the JSON is there, never that the fix was
cancelled.
"""

import argparse
import os
import sys
from pathlib import Path

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_CANCELLED,
    EXIT_OK,
    clear_progress,
    print_error,
    print_lines,
)
from anima_merger.cli_compat_fix_format import (
    check_summary,
    report_lines,
    result_lines,
    understood_lines,
)
from anima_merger.cli_format import safe_text
from anima_merger.cli_op_report import announce, check_disk_space, write_report_file
from anima_merger.cli_parsers import KEEP_PRECISION
from anima_merger.cli_run import byte_progress, guarded
from anima_merger.core.analyze_export import check_json_destination, write_json
from anima_merger.core.compat_fix import (
    check_compat_fix,
    estimate_compat_fix_bytes,
    run_compat_fix,
)
from anima_merger.core.compat_fix_export import fix_check_document, fix_result_document
from anima_merger.core.compat_fix_request import CompatFixRequest
from anima_merger.core.compat_fix_types import LoraFixCheck, LoraFixResult
from anima_merger.core.io import read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.precision import Precision

_SUBJECT = "fixed LoRA"


def _request(args: argparse.Namespace) -> CompatFixRequest:
    return CompatFixRequest(
        read_header(args.keep),
        read_header(args.fix),
        amount=args.amount,
        directions=args.directions,
        side=args.side,
        blocks=args.blocks,
        precision=None if args.precision == KEEP_PRECISION else Precision(args.precision),
        metadata=MetadataMode(args.metadata),
        hash_sources=not args.no_hash,
        reference_source_blocks=args.keep_source_blocks,
        fix_source_blocks=args.fix_source_blocks,
    )


def _write_json(document: dict[str, object], dest: Path | None, *, lora: Path | None) -> int:
    """Write the JSON if one was asked for and print where; the exit code. `lora` is the LoRA
    already published, which stays when the JSON cannot be written."""
    if dest is None:
        return EXIT_OK
    advice = (
        "To get the report, run the same command again with --check --json NEW.json, a new "
        "file name"
    )
    return write_report_file(
        lambda: write_json(document, dest), kind="JSON", lora=lora, advice=advice
    )


def _stop_for_space(problems: list[str], *, check: bool) -> int:
    for problem in problems:
        print_error(problem, group="writing")  # the free space of the disk
    if check:
        print_lines(
            ["Check failed: 1 error. The conflict fix would not start. Nothing was created."]
        )
    else:
        print_error(
            "the conflict fix was not started because of the errors above. Nothing was created"
        )
    return EXIT_BAD_INPUT


def _checked(request: CompatFixRequest, dest: Path) -> LoraFixCheck:
    try:
        return check_compat_fix(request, dest, progress=byte_progress(sys.stderr, "check"))
    finally:
        clear_progress(sys.stderr)


def _check_job(request: CompatFixRequest, dest: Path, json_dest: Path | None) -> int:
    check = _checked(request, dest)
    line, problems = check_disk_space(_SUBJECT, check.estimated_bytes, dest, exact=True)
    print_lines([line])
    if problems:
        return _stop_for_space(problems, check=True)
    announce(check.report.findings)
    print_lines(report_lines(check.report))
    code = _write_json(fix_check_document(check), json_dest, lora=None)
    if code == EXIT_OK:
        print_lines([check_summary(len(check.report.findings), json_written=json_dest is not None)])
    return code


def _after_the_lora_text(lora: Path, json_dest: Path | None) -> str:
    """What is true when the run is cut short after the LoRA was written: the LoRA is complete,
    and the JSON is there or is not (it is published whole or not at all)."""
    head = f"The LoRA is already written and complete at {safe_text(str(lora))}"
    if json_dest is None:
        return f"{head}; no JSON was asked for, only the printing of the report was cut short."
    if json_dest.exists():
        return f"{head}, and the JSON is written at {safe_text(str(json_dest))}."
    return (
        f"{head}; the JSON was not written. To get the report, run the same command again with "
        "--check --json NEW.json, a new file name."
    )


def _finish_run(result: LoraFixResult, request: CompatFixRequest, json_dest: Path | None) -> int:
    """The end of a real run: the LoRA is on disk, so a Ctrl+C or a closed pipe here must not say
    the fix was cancelled."""
    try:
        announce(result.report.findings)
        print_lines(result_lines(result, result.size_bytes, request.reference.path))
        return _write_json(fix_result_document(result), json_dest, lora=result.path)
    except (KeyboardInterrupt, Cancelled):
        print_lines(["Interrupted. " + _after_the_lora_text(result.path, json_dest)], stderr=True)
        return EXIT_CANCELLED
    except BrokenPipeError:
        print_lines(
            ["The output was closed. " + _after_the_lora_text(result.path, json_dest)], stderr=True
        )
        raise


def _run_job(request: CompatFixRequest, dest: Path, json_dest: Path | None) -> int:
    # The size is exact (see `estimate_compat_fix_bytes`) and comes from the headers, so a real
    # run stays one pass: the check is not run first.
    needed = estimate_compat_fix_bytes(request, dest)
    line, problems = check_disk_space(_SUBJECT, needed, dest, exact=True)
    print_lines([line])
    if problems:
        return _stop_for_space(problems, check=False)
    try:
        result = run_compat_fix(
            request, dest, protected=[], progress=byte_progress(sys.stderr, "fix")
        )
    finally:
        clear_progress(sys.stderr)
    return _finish_run(result, request, json_dest)


def _compat_fix(args: argparse.Namespace) -> int:
    json_dest = None if args.json is None else check_json_destination(args.json)
    request = _request(args)
    dest = Path(os.path.abspath(args.out))
    print_lines(understood_lines(request, prepare_merge(request.merge_request()), dest))
    if args.check:
        return _check_job(request, dest, json_dest)
    return _run_job(request, dest, json_dest)


def run_compat_fix_command(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _compat_fix(args), cancelled="Conflict fix cancelled.")
