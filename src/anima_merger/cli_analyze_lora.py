"""The LoRA side of `anima-merger analyze`.

Called by `cli_analyze` once the destinations were checked and the header was read. The weights
are measured by a module that is imported only when they are needed, so `--header-only` never
loads torch. Files: the JSON document of `core.lora_analysis_export`, and a CSV with one row per
module (`MODULE_COLUMNS`; numbers with 6 significant digits, an empty cell for a number that is
not known, text cells quoted against spreadsheet formulas).
"""

import argparse
import sys
from pathlib import Path

from anima_merger.cli import clear_progress, print_lines, progress_for
from anima_merger.cli_analyze_lora_format import lora_lines
from anima_merger.cli_heatmap import print_heatmaps
from anima_merger.cli_op_format import csv_number, written_line
from anima_merger.cli_run import size_of
from anima_merger.core.analyze_export import write_csv, write_json
from anima_merger.core.escape import csv_text_cell
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_errors import CheckpointNotLora
from anima_merger.core.lora_analysis_export import lora_analysis_document
from anima_merger.core.lora_analysis_types import MODULE_COLUMNS, LoraAnalysis, ModuleRow
from anima_merger.heatmap import heatmap_from_lora


def _count(value: int | None) -> str:
    return "" if value is None else str(value)


def _row(row: ModuleRow) -> list[str]:
    return [
        csv_text_cell(row.module),
        csv_text_cell(row.group),
        _count(row.block),
        "" if row.component is None else csv_text_cell(row.component),
        str(row.rank),
        csv_number(row.alpha),
        csv_number(row.scale),
        csv_number(row.norm),
        csv_number(row.energy),
        _count(row.effective_rank_90),
        _count(row.effective_rank_95),
    ]


def module_rows(analysis: LoraAnalysis) -> list[list[str]]:
    """The rows of the CSV table, one per module, in the order of `MODULE_COLUMNS`."""
    return [_row(row) for row in analysis.modules]


def _write_files(
    analysis: LoraAnalysis, json_dest: Path | None, csv_dest: Path | None
) -> list[str]:
    written = []
    if json_dest is not None:
        written.append(write_json(lora_analysis_document(analysis), json_dest))
    if csv_dest is not None:
        written.append(write_csv(MODULE_COLUMNS, module_rows(analysis), csv_dest))
    return [written_line(path, size_of(path)) for path in written]


def analyze_lora_file(
    header: SafetensorsHeader,
    args: argparse.Namespace,
    json_dest: Path | None,
    csv_dest: Path | None,
) -> int | None:
    """Analyze, print and export a LoRA; the exit code, or None when the file turned out to be
    an Anima checkpoint (the caller then analyzes it as one). A file that cannot be analyzed
    raises `LoraNotAnalyzable`, which the guard of the command turns into exit code 1."""
    try:
        analysis = analyze_lora(
            header,
            source_blocks=args.source_blocks,
            read_weights=not args.header_only,
            progress=progress_for(sys.stderr, "analyze"),
        )
    except CheckpointNotLora:
        return None
    finally:
        clear_progress(sys.stderr)
    print_lines(lora_lines(analysis, weights_read=not args.header_only))
    if args.heatmap:
        print_heatmaps(lambda: [heatmap_from_lora(analysis)])
    print_lines(_write_files(analysis, json_dest, csv_dest))
    return 0
