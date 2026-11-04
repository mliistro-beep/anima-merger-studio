"""The `anima-merger analyze` command: report what a checkpoint is and whether it looks healthy.

Imported by `cli` only when the command is used. With `--header-only` torch is never loaded
(the weights are read by a module that is imported only when they are needed).

Order of the run: check the destinations of --json and --csv (so a refused name stops the run
before any work), read the header, analyze, print the report, write the files, then the exit
code. Problems found in the weights are results (exit 0); a file that is not an Anima checkpoint,
or that the structure check rejected, is exit 1 (a rejected one is still printed and exported).
"""

import argparse
import sys
from pathlib import Path

from anima_merger.cli import EXIT_BAD_INPUT, EXIT_OK, clear_progress, print_error, print_lines
from anima_merger.cli_analyze_format import analysis_lines, not_checkpoint_text
from anima_merger.cli_op_format import written_line
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_export import (
    analysis_document,
    check_csv_destination,
    check_json_destination,
    write_analysis_csv,
    write_json,
)
from anima_merger.core.analyze_types import CheckpointAnalysis
from anima_merger.core.arch import LoraNotCheckpoint, NotAnimaModel
from anima_merger.core.inspect import classify_header
from anima_merger.core.io import SafetensorsHeader, read_header


def _write_files(
    analysis: CheckpointAnalysis, json_dest: Path | None, csv_dest: Path | None
) -> list[str]:
    written = []
    if json_dest is not None:
        written.append(write_json(analysis_document(analysis), json_dest))
    if csv_dest is not None:
        written.append(write_analysis_csv(analysis, csv_dest))
    return [written_line(path, size_of(path)) for path in written]


def _not_checkpoint(header: SafetensorsHeader, error: Exception) -> int:
    text = not_checkpoint_text(
        str(header.path),
        classify_header(header),
        is_lora=isinstance(error, LoraNotCheckpoint),
    )
    print_error(text)
    return EXIT_BAD_INPUT


def _analyze(args: argparse.Namespace) -> int:
    json_dest = None if args.json is None else check_json_destination(args.json)
    csv_dest = None if args.csv is None else check_csv_destination(args.csv)
    header = read_header(args.file)
    try:
        analysis = analyze_checkpoint(
            header,
            read_weights=not args.header_only,
            progress=byte_progress(sys.stderr, "analyze"),
        )
    except (LoraNotCheckpoint, NotAnimaModel) as error:
        return _not_checkpoint(header, error)
    finally:
        clear_progress(sys.stderr)
    print_lines(analysis_lines(analysis, weights_read=not args.header_only))
    print_lines(_write_files(analysis, json_dest, csv_dest))
    if analysis.rejection is not None:
        print_error(f"{analysis.file_name!r}: {analysis.rejection.message}")
        return EXIT_BAD_INPUT
    return EXIT_OK


def run_analyze(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _analyze(args), cancelled="Analysis cancelled; nothing was written.")
