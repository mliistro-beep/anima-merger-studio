"""The `anima-merger extract` command: a LoRA from the difference of two checkpoints.

Imported by `cli` only when the command is used: the extraction needs torch.

Order of the run: check the destination of `--csv` (so a refused name stops the run before any
work), read the headers of both checkpoints and recognize them, print what was understood, run
the checks on the headers and print what they found, check the disk space, then extract. A finding
that is an error stops the run with exit code 1; warnings are printed with their reliability
label and the work goes on. No weight is read before the checks have passed, and `--check` reads
none at all: it prints what the headers say and creates nothing. The space is checked on the
largest size the plan can give, from the headers only. The core writes to a `*.partial` file
renamed when the job is complete, so a failure or Ctrl+C leaves nothing, and the checkpoints are
never overwritten. The CSV is written after the LoRA; if that fails the LoRA stays and the
message says so.
"""

import argparse
import os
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
from anima_merger.cli_extract_format import (
    CSV_COLUMNS,
    check_lines,
    check_summary,
    csv_rows,
    result_lines,
    understood_lines,
)
from anima_merger.cli_extract_parser import DEFAULT_RANK
from anima_merger.cli_op_format import warning_lines
from anima_merger.cli_op_report import (
    announce,
    check_disk_space,
    report_findings,
    write_table,
)
from anima_merger.cli_parsers import KEEP_PRECISION
from anima_merger.cli_rank_options import rank_rule_for
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.analyze_export import check_csv_destination, write_csv
from anima_merger.core.io import read_header
from anima_merger.core.lora_extract import check_lora_extract, extract_lora
from anima_merger.core.lora_extract_plan import build_extract_plan, prepare_extract
from anima_merger.core.lora_extract_request import ExtractGroup, LoraExtractRequest
from anima_merger.core.lora_extract_result import ExtractedModule
from anima_merger.core.precision import Precision


def _request(args: argparse.Namespace) -> LoraExtractRequest:
    include = frozenset({ExtractGroup.ATTN_MLP, *(ExtractGroup(name) for name in args.include)})
    return LoraExtractRequest(
        read_header(args.base),
        read_header(args.tuned),
        rule=rank_rule_for(args, DEFAULT_RANK if args.rank is None else args.rank),
        include=include,
        file_format=args.format,
        precision=None if args.precision == KEEP_PRECISION else Precision(args.precision),
        hash_sources=not args.no_hash,
    )


_CSV_ADVICE = (
    "Fix the cause (free space, folder permissions), then run extract again with a new --out "
    "name and --csv NEW.csv; the extraction runs again from the start (about 2 minutes for two "
    "4 GB checkpoints on CPU)"
)


def _write_table(modules: Sequence[ExtractedModule], csv_dest: Path | None, *, lora: Path) -> int:
    return write_table(
        write_csv, CSV_COLUMNS, csv_rows(modules), csv_dest, lora=lora, advice=_CSV_ADVICE
    )


def _extract_job(
    request: LoraExtractRequest, dest: Path, shown: list[str], csv_dest: Path | None
) -> int:
    try:
        result = extract_lora(
            request, dest, protected=[], progress=byte_progress(sys.stderr, "extract")
        )
    finally:
        clear_progress(sys.stderr)
    announce(result.findings)
    late = [w for w in result.warnings if w not in shown]
    print_lines(warning_lines(late))
    print_lines(result_lines(result, size_of(result.path), warned=bool(shown or late)))
    return _write_table(result.modules, csv_dest, lora=result.path)


def _stop(check: bool, errors: int, warnings: int) -> int:
    """End the run on errors: the `--check` summary, or the sentence that nothing was started."""
    if check:
        print_lines([check_summary(errors, warnings)])
    else:
        print_error(
            "the extraction was not started because of the errors above. Nothing was created"
        )
    return EXIT_BAD_INPUT


def _extract(args: argparse.Namespace) -> int:
    csv_dest = None if args.csv is None else check_csv_destination(args.csv)
    request = _request(args)
    dest = Path(os.path.abspath(args.out))
    plan = build_extract_plan(request, prepare_extract(request))
    print_lines(understood_lines(request, plan, dest, rank_given=args.rank is not None))
    check = check_lora_extract(request, dest, scan=False)  # the headers only
    announce(check.findings)
    shown = report_findings(check.report, extra=check.warnings)
    if check.report.has_errors:
        return _stop(args.check, len(check.report.errors), len(shown))
    line, problems = check_disk_space("LoRA", check.estimated_bytes, dest, exact=False)
    print_lines([line])
    for problem in problems:
        print_error(problem, group="writing")  # the free space of the disk
    if problems:
        return _stop(args.check, len(problems), len(shown))
    if not args.check:
        return _extract_job(request, dest, shown, csv_dest)
    print_lines([*check_lines(check), check_summary(0, len(shown))])
    return EXIT_OK


def run_extract(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _extract(args), cancelled="LoRA extraction cancelled.")
