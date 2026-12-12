"""The `anima-merger compare` command: how far apart two checkpoints are, block by block.

Imported by `cli` only when the command is used (the comparison needs torch). The destinations of
--json and --csv are checked first, so a refused name stops the run before any work; the files
are written after the report is printed.
"""

import argparse
import sys
from pathlib import Path

from anima_merger.cli import EXIT_BAD_INPUT, EXIT_OK, clear_progress, print_error, print_lines
from anima_merger.cli_compare_format import comparison_lines
from anima_merger.cli_format import safe_text
from anima_merger.cli_heatmap import print_heatmaps
from anima_merger.cli_op_format import written_line
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.analyze_compare import compare_checkpoints
from anima_merger.core.analyze_compare_types import Comparison
from anima_merger.core.analyze_export import (
    check_csv_destination,
    check_json_destination,
    comparison_document,
    write_comparison_csv,
    write_json,
)
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import TensorReadError, TensorValueTooLarge
from anima_merger.heatmap import heatmap_from_comparison

_DAMAGED_ADVICE = (
    "Run 'anima-merger analyze FILE' on the files to find every damaged tensor before comparing"
)


def _write_files(
    comparison: Comparison, json_dest: Path | None, csv_dest: Path | None
) -> list[str]:
    written = []
    if json_dest is not None:
        written.append(write_json(comparison_document(comparison), json_dest))
    if csv_dest is not None:
        written.append(write_comparison_csv(comparison, csv_dest))
    return [written_line(path, size_of(path)) for path in written]


def _compare(args: argparse.Namespace) -> int:
    json_dest = None if args.json is None else check_json_destination(args.json)
    csv_dest = None if args.csv is None else check_csv_destination(args.csv)
    header_a, header_b = read_header(args.a), read_header(args.b)
    try:
        comparison = compare_checkpoints(
            header_a, header_b, progress=byte_progress(sys.stderr, "compare")
        )
    except TensorValueTooLarge as error:  # not damage: the value just does not fit float32
        print_error(safe_text(str(error)), error=error)
        return EXIT_BAD_INPUT
    except TensorReadError as error:
        print_error(f"{safe_text(str(error))}. {_DAMAGED_ADVICE}", error=error)
        return EXIT_BAD_INPUT
    finally:
        clear_progress(sys.stderr)
    print_lines(comparison_lines(comparison))
    if args.heatmap:
        print_heatmaps(lambda: [heatmap_from_comparison(comparison)])
    print_lines(_write_files(comparison, json_dest, csv_dest))
    return EXIT_OK


def run_compare(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _compare(args), cancelled="Comparison cancelled; nothing was written.")
