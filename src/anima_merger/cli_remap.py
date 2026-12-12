"""The `anima-merger remap` command: move a LoRA to a larger generation of Anima.

Imported by `cli` only when the command is used: the remap needs torch. A checkpoint is never
remapped on its own: the core says why, and this command prints that explanation.
"""

import argparse
import os
import sys
from pathlib import Path

from anima_merger.cli import clear_progress, print_lines
from anima_merger.cli_op_format import warning_lines, written_line
from anima_merger.cli_op_report import announce
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.inspect import FileKind, classify_header
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.remap_checkpoint import remap_checkpoint
from anima_merger.core.remap_lora import remap_lora


def _remap(args: argparse.Namespace) -> None:
    header: SafetensorsHeader = read_header(args.file)
    if classify_header(header).kind is FileKind.CHECKPOINT:
        remap_checkpoint(header, args.out, args.blocks, protected=[])  # always raises
    try:
        result = remap_lora(
            header,
            args.out,
            args.blocks,
            source_blocks=args.source_blocks,
            protected=[],
            progress=byte_progress(sys.stderr, "remap"),
        )
    finally:
        clear_progress(sys.stderr)
    written = Path(os.path.abspath(result.path))
    announce(result.findings)
    print_lines(
        [
            f"Source generation: {result.source_blocks} blocks",
            f"Target generation: {result.target_blocks} blocks",
            *warning_lines(result.warnings),
            written_line(written, size_of(written)),
        ]
    )


def run_remap(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _remap(args), cancelled="Remap cancelled; nothing was written.")
