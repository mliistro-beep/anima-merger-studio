"""The `anima-merger convert` command: precision, LoRA format or checkpoint prefix of one file.

Imported by `cli` only when the command is used: the conversions need torch.
"""

import argparse
import os
import sys
from pathlib import Path

from anima_merger.cli import clear_progress, print_lines
from anima_merger.cli_op_format import warning_lines, written_line
from anima_merger.cli_op_report import announce
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.lora_format.convert import convert_lora_format
from anima_merger.core.precision import Precision, convert_precision
from anima_merger.core.remap_checkpoint import convert_checkpoint_prefix
from anima_merger.core.safety_types import Finding, messages


def _written(
    header: SafetensorsHeader, args: argparse.Namespace, progress: ProgressFn | None
) -> tuple[Path, tuple[Finding, ...]]:
    """Run the one conversion that was asked for; the file written and the findings."""
    if args.format is not None:
        lora = convert_lora_format(header, args.out, args.format, protected=[], progress=progress)
        return lora.path, lora.findings
    if args.prefix is not None:
        renamed = convert_checkpoint_prefix(
            header, args.out, args.prefix, protected=[], progress=progress
        )
        return renamed.path, renamed.findings
    precise = convert_precision(
        header, args.out, Precision(args.precision), protected=[], progress=progress
    )
    return precise.path, precise.findings


def _convert(args: argparse.Namespace) -> None:
    header = read_header(args.file)
    try:
        path, findings = _written(header, args, byte_progress(sys.stderr, "convert"))
    finally:
        clear_progress(sys.stderr)
    written = Path(os.path.abspath(path))
    announce(findings)
    print_lines([*warning_lines(messages(findings)), written_line(written, size_of(written))])


def run_convert(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _convert(args), cancelled="Conversion cancelled; nothing was written.")
