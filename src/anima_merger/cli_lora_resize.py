"""The `anima-merger lora-resize` command: lower the rank of a LoRA.

Imported by `cli` only when the command is used: the resize needs torch.

Order of the run: check the destination of `--csv` (so a refused name stops the run before any
work), read the header and recognize the LoRA, print what was understood, run the checks and print
what they found, check the disk space, then resize. A finding that is an error stops the run with
exit code 1; warnings are printed with their reliability label and the work goes on. The space is
checked on the largest size the rule can give, from the headers only; a real run reads the factors
once, inside the resize. `--check` reads them (a scan) and prints the exact numbers, and creates no
LoRA. The core writes to a `*.partial` file renamed when the job is complete, so a failure or
Ctrl+C leaves nothing, and the source is never overwritten. The CSV is written after the LoRA; if
that fails the LoRA stays and the message says so.
"""

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_OK,
    clear_progress,
    print_error,
    print_lines,
)
from anima_merger.cli_lora_resize_format import (
    CSV_COLUMNS,
    CsvOutcome,
    check_lines,
    check_summary,
    csv_rows,
    result_lines,
    understood_lines,
)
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
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.lora_merge_errors import FormatCannotHoldTextEncoder
from anima_merger.core.lora_merge_prepare import PreparedMerge, prepare_merge
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.lora_resize import (
    LoraResizeCheck,
    LoraResizeRequest,
    ResizeModule,
    check_lora_resize,
    resize_lora,
)
from anima_merger.core.precision import Precision

_PEFT_TEXT_ENCODER = (
    "the PEFT format has no text encoder part, and the resized LoRA would have one (modules "
    "whose keys start with lora_te_). Add --no-te to leave that part out, or use --format "
    "kohya (the default), which can hold it"
)


class LoraResizeInputError(AnimaMergerError):
    """The options of the resize cannot be carried out."""


def _request(
    args: argparse.Namespace, header: SafetensorsHeader
) -> tuple[LoraResizeRequest, PreparedMerge]:
    """The request and the LoRA recognized for it.

    The rank rule needs the largest rank of the file when `--rank` is not given, which is known
    only after the LoRA is recognized: a fixed rank of 1 stands in until then.
    """
    probe = LoraResizeRequest(
        header,
        RankRule(RankMethod.FIXED, None, 1),
        source_blocks=args.source_blocks,
        include_text_encoder=not args.no_te,
        metadata=MetadataMode(args.metadata),
        file_format=args.format,
        precision=None if args.precision == KEEP_PRECISION else Precision(args.precision),
        hash_sources=not args.no_hash,
    )
    prepared = prepare_merge(probe.as_merge_request())
    rank = args.rank if args.rank is not None else _largest_rank(prepared, probe)
    return replace(probe, rule=rank_rule_for(args, rank)), prepared


def _largest_rank(prepared: PreparedMerge, request: LoraResizeRequest) -> int:
    parsed = prepared.loras[0].source.parsed
    modules = (
        (*parsed.modules, *parsed.text_encoder_modules)
        if request.include_text_encoder
        else parsed.modules
    )
    if not modules:
        raise LoraResizeInputError(
            "this LoRA has only a text encoder part, so leaving it out leaves no module to "
            "resize, so there is no largest rank to take. Remove --no-te"
        )
    return max(module.rank for module in modules)


def _check(request: LoraResizeRequest, dest: Path, *, scan: bool) -> LoraResizeCheck:
    try:
        if not scan:
            return check_lora_resize(request, dest, scan=False)
        try:
            return check_lora_resize(
                request, dest, scan=True, progress=byte_progress(sys.stderr, "scan")
            )
        finally:
            clear_progress(sys.stderr)
    except FormatCannotHoldTextEncoder as exc:
        raise LoraResizeInputError(_PEFT_TEXT_ENCODER) from exc


def _report_findings(check: LoraResizeCheck, already: Sequence[str] = ()) -> list[str]:
    announce(check.findings)
    return report_findings(check.report, already=already, extra=check.warnings)


def _write_table(
    modules: tuple[ResizeModule, ...], csv_dest: Path | None, *, lora: Path | None
) -> int:
    advice = (
        f"To get the table, run the {'same command' if lora else 'command'} again with --check "
        "--csv NEW.csv, a new file name"
    )
    return write_table(
        write_csv, CSV_COLUMNS, csv_rows(modules), csv_dest, lora=lora, advice=advice
    )


def _resize_job(
    request: LoraResizeRequest,
    dest: Path,
    shown: list[str],
    csv_dest: Path | None,
) -> int:
    try:
        result = resize_lora(
            request, dest, protected=[], progress=byte_progress(sys.stderr, "resize")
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
        print_lines([check_summary(errors, warnings, csv="none")])
    else:
        print_error(
            "the LoRA resize was not started because of the errors above. Nothing was created"
        )
    return EXIT_BAD_INPUT if errors else EXIT_OK


def _check_with_scan(
    request: LoraResizeRequest, dest: Path, shown: list[str]
) -> tuple[LoraResizeCheck, list[str]]:
    """The check that reads the factors, run only after the header-only one found no error: the
    findings are printed once, the new warnings (the energy) only."""
    check = _check(request, dest, scan=True)
    return check, _report_findings(check, shown)


def _lora_resize(args: argparse.Namespace) -> int:
    csv_dest = None if args.csv is None else check_csv_destination(args.csv)
    request, prepared = _request(args, read_header(args.lora))
    dest = Path(os.path.abspath(args.out))
    print_lines(understood_lines(request, prepared, dest))
    check = _check(request, dest, scan=False)  # the headers only: no factor is read yet
    shown = _report_findings(check)
    if check.report.has_errors:
        return _stop(args.check, len(check.report.errors), len(shown))
    if args.check:
        check, shown = _check_with_scan(request, dest, shown)
    line, problems = check_disk_space(
        "resized LoRA",
        check.estimated_bytes,
        dest,
        exact=args.check or not request.rule.is_dynamic,
    )
    print_lines([line])
    for problem in problems:
        print_error(problem, group="writing")  # the free space of the disk
    if problems:
        return _stop(args.check, len(problems), len(shown))
    if not args.check:
        return _resize_job(request, dest, shown, csv_dest)
    print_lines(check_lines(check))
    code = _write_table(check.modules, csv_dest, lora=None)
    table: CsvOutcome = "none"
    if csv_dest is not None:
        table = "written" if code == EXIT_OK else "failed"
    print_lines([check_summary(0, len(shown), csv=table)])
    return code


def run_lora_resize(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _lora_resize(args), cancelled="LoRA resize cancelled.")
