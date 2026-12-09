"""The `anima-merger lora-merge` command: merge several LoRAs into one new LoRA.

Imported by `cli` only when the command is used: the merge needs torch.

Order of the run: read the headers and recognize the LoRAs (this fixes the generation the merge
ends in), read the block weights against that generation, print what was understood, run the
checks and print what they found, check the disk space, then merge. A finding that is an error
stops the run with exit code 1; warnings are printed with their reliability label and the work
goes on. The core writes to a `*.partial` file renamed when the job is complete, so a failure or
Ctrl+C leaves nothing, and the sources are never overwritten.
"""

import argparse
import os
import sys
from pathlib import Path

from anima_merger.cli import (
    EXIT_BAD_INPUT,
    EXIT_OK,
    clear_progress,
    print_error,
    print_lines,
)
from anima_merger.cli_lora_entries import LoraInputError, read_entry, weighted_entry
from anima_merger.cli_lora_groups import GROUPS_DEST, LoraGroup
from anima_merger.cli_lora_merge_format import (
    check_summary,
    lora_module_total,
    result_lines,
    understood_lines,
)
from anima_merger.cli_op_format import warning_lines
from anima_merger.cli_op_report import announce, check_disk_space, report_findings
from anima_merger.cli_parsers import KEEP_PRECISION
from anima_merger.cli_rank_options import rank_rule_for
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.lora_merge import check_lora_merge, merge_loras
from anima_merger.core.lora_merge_errors import FormatCannotHoldTextEncoder
from anima_merger.core.lora_merge_prepare import PreparedMerge, prepare_merge
from anima_merger.core.lora_merge_request import (
    LoraMergeRequest,
    MergeMode,
    MetadataMode,
)
from anima_merger.core.lora_merge_result import MergeCheck
from anima_merger.core.precision import Precision

_PEFT_TEXT_ENCODER = (
    "the PEFT format has no text encoder part, and the merged LoRA would have one (modules "
    "whose keys start with lora_te_). Add --no-te to leave that part out, or use --format "
    "kohya (the default), which can hold it"
)


def _request(args: argparse.Namespace) -> tuple[LoraMergeRequest, PreparedMerge]:
    """The request with the block weights read for the generation the merge ends in, and the
    LoRAs recognized for that request."""
    groups: tuple[LoraGroup, ...] = getattr(args, GROUPS_DEST)
    entries = tuple(read_entry(n, group) for n, group in enumerate(groups, start=1))
    request = LoraMergeRequest(
        entries,
        mode=MergeMode(args.mode),
        rank_rule=None if args.rank is None else rank_rule_for(args, args.rank),
        include_text_encoder=not args.no_te,
        metadata=MetadataMode(args.metadata),
        file_format=args.format,
        precision=None if args.precision == KEEP_PRECISION else Precision(args.precision),
        hash_sources=not args.no_hash,
    )
    first = prepare_merge(request)  # headers only: this tells the target generation
    weighted = request.with_entries(
        tuple(
            weighted_entry(n, entry, group, first)
            for n, (entry, group) in enumerate(zip(entries, groups, strict=True), start=1)
        )
    )
    return weighted, prepare_merge(weighted)


def _check(request: LoraMergeRequest, dest: Path) -> MergeCheck:
    try:
        return check_lora_merge(request, dest)
    except FormatCannotHoldTextEncoder as exc:
        raise LoraInputError(_PEFT_TEXT_ENCODER) from exc


def _merge_job(request: LoraMergeRequest, dest: Path, check: MergeCheck, total: int) -> None:
    try:
        result = merge_loras(
            request, dest, protected=[], progress=byte_progress(sys.stderr, "merge")
        )
    finally:
        clear_progress(sys.stderr)
    already_shown = {finding.message for finding in check.report.warnings}
    announce(result.findings)
    late = [w for w in result.warnings if w not in already_shown]
    print_lines(warning_lines(late))
    warned = bool(check.report.warnings or late)
    print_lines(
        result_lines(
            result,
            size_of(result.path),
            total,
            warned=warned,
            dynamic_rank=request.rank_rule is not None,
        )
    )


def _stop(check: bool, errors: int, warnings: int) -> int:
    """End the run on errors: the `--check` summary, or the sentence that nothing was started."""
    if check:
        print_lines([check_summary(errors, warnings)])
    else:
        print_error(
            "the LoRA merge was not started because of the errors above. Nothing was created"
        )
    return EXIT_BAD_INPUT if errors else EXIT_OK


def _lora_merge(args: argparse.Namespace) -> int:
    request, prepared = _request(args)
    dest = Path(os.path.abspath(args.out))
    print_lines(understood_lines(request, prepared, dest))
    check = _check(request, dest)
    report_findings(check.report)
    warnings = len(check.report.warnings)
    if check.report.has_errors:
        return _stop(args.check, len(check.report.errors), warnings)
    line, problems = check_disk_space(
        "merged LoRA", check.estimated_bytes, dest, exact=request.rank_rule is None
    )
    print_lines([line])
    for problem in problems:
        print_error(problem, group="writing")  # the free space of the disk
    if args.check or problems:
        return _stop(args.check, len(problems), warnings)
    _merge_job(request, dest, check, lora_module_total(request, prepared))
    return EXIT_OK


def run_lora_merge(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _lora_merge(args), cancelled="LoRA merge cancelled.")
