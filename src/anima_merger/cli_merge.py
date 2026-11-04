"""The `anima-merger merge` command: merge two or more checkpoints into a new one.

Imported by `cli` only when the command is used: the merge needs torch.

Order of the run: read the headers, build the weights and the request, print what was
understood, run the safety checks and print what they found, then merge. A finding that is an
error stops the run with exit code 1; warnings are printed with their reliability label and the
work goes on.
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
from anima_merger.cli_merge_format import (
    check_summary,
    finding_text,
    result_lines,
    understood_lines,
)
from anima_merger.cli_merge_usage import DEFAULT_GLOBAL_WEIGHT
from anima_merger.cli_op_format import warning_lines
from anima_merger.cli_parsers import KEEP_PRECISION
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.arch import ArchProfile, detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.merge_ckpt import check_merge, merge_checkpoints
from anima_merger.core.merge_request import DEFAULT_OUTPUT_PREFIX, MergeRequest
from anima_merger.core.precision import Precision
from anima_merger.core.safety_types import SafetyReport
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_presets import preset_weights, random_weights
from anima_merger.core.weights_text import parse_weights


def _bounds(args: argparse.Namespace) -> dict[str, float]:
    """`low` and `high` as given; what is missing is left to the defaults of the core (0 and 1)."""
    given = {"low": args.low, "high": args.high}
    return {name: value for name, value in given.items() if value is not None}


def _weights(args: argparse.Namespace, profile: ArchProfile) -> BlockWeights:
    if args.preset is not None:
        return preset_weights(profile, args.preset, **_bounds(args))
    if args.random_seed is not None:
        return random_weights(profile, args.random_seed, **_bounds(args))
    return parse_weights(profile, DEFAULT_GLOBAL_WEIGHT if args.weights is None else args.weights)


def _request(args: argparse.Namespace) -> tuple[MergeRequest, str]:
    headers = tuple(read_header(path) for path in args.models)
    model_a = detect_anima(headers[0])
    weights = _weights(args, model_a.profile)
    request = MergeRequest(
        method=args.method,
        inputs=headers,
        weights=weights,
        precision=None if args.precision == KEEP_PRECISION else Precision(args.precision),
        output_prefix=None if args.keep_prefix else DEFAULT_OUTPUT_PREFIX,
        new_blocks=args.new_blocks,
        seed=args.random_seed,
        hash_sources=not args.no_hash,
    )
    return request, model_a.prefix


def _report_findings(report: SafetyReport) -> None:
    """Warnings on the output, errors on the error stream, each with its reliability label."""
    print_lines(f"warning: {finding_text(f)}" for f in report.warnings)
    for finding in report.errors:
        print_error(finding_text(finding))


def _run_merge_job(request: MergeRequest, dest: Path, report: SafetyReport) -> None:
    try:
        result = merge_checkpoints(
            request, dest, protected=[], progress=byte_progress(sys.stderr, "merge")
        )
    finally:
        clear_progress(sys.stderr)
    already_shown = {finding.message for finding in report.warnings}
    late = [w for w in result.warnings if w not in already_shown]
    print_lines(warning_lines(late))
    warned = bool(report.warnings or late)
    print_lines(result_lines(result, request, size_of(result.path), warned=warned))


def _merge(args: argparse.Namespace) -> int:
    request, prefix_a = _request(args)
    dest = Path(os.path.abspath(args.out))
    print_lines(understood_lines(request, dest, prefix_a))
    report = check_merge(request, dest)
    _report_findings(report)
    if args.check:
        print_lines([check_summary(len(report.errors), len(report.warnings))])
        return EXIT_BAD_INPUT if report.has_errors else EXIT_OK
    if report.has_errors:
        print_error("the merge was not started because of the errors above. Nothing was created")
        return EXIT_BAD_INPUT
    _run_merge_job(request, dest, report)
    return EXIT_OK


def run_merge(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _merge(args), cancelled="Merge cancelled; no output file was written.")
