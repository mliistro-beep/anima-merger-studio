"""The `anima-merger analyze` command: report what a checkpoint is and whether it looks healthy.

Imported by `cli` only when the command is used. With `--header-only` torch is never loaded
(the weights are read by a module that is imported only when they are needed).

Order of the run: check the destinations of --json and --csv (so a refused name stops the run
before any work), read the header, decide from it what the file is, analyze, print the report,
write the files, then the exit code. A LoRA goes to `cli_analyze_lora`; a checkpoint is analyzed
here. If the header and the analysis disagree about which of the two a file is, the analysis
wins. Problems found in the weights are results (exit 0); a file that is not an Anima
checkpoint or LoRA, a LoRA that cannot be analyzed, or a checkpoint that the structure check
rejected, is exit 1 (a rejected checkpoint is still printed and exported).
"""

import argparse
import sys
from functools import partial
from pathlib import Path

from anima_merger.cli import EXIT_BAD_INPUT, EXIT_OK, clear_progress, print_error, print_lines
from anima_merger.cli_analyze_format import analysis_lines, not_checkpoint_text
from anima_merger.cli_analyze_lora import analyze_lora_file
from anima_merger.cli_format import safe_text
from anima_merger.cli_heatmap import print_heatmaps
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
from anima_merger.core.inspect import FileKind, FileReport, classify_header
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.heatmap import heatmap_from_checkpoint


def _write_files(
    analysis: CheckpointAnalysis, json_dest: Path | None, csv_dest: Path | None
) -> list[str]:
    written = []
    if json_dest is not None:
        written.append(write_json(analysis_document(analysis), json_dest))
    if csv_dest is not None:
        written.append(write_analysis_csv(analysis, csv_dest))
    return [written_line(path, size_of(path)) for path in written]


_LORA_KINDS = (FileKind.LORA, FileKind.LORA_REJECTED)
_CHECKPOINT_KINDS = (FileKind.CHECKPOINT, FileKind.CHECKPOINT_REJECTED)
_UNSUPPORTED_LORA_GROUP = "unsupported-lora"
_SOURCE_BLOCKS_REFUSED = (
    "{name}: --source-blocks applies to LoRAs only, and this file is an Anima checkpoint (it "
    "has no source generation to choose). Run it without --source-blocks"
)


def _not_checkpoint(header: SafetensorsHeader) -> int:
    print_error(not_checkpoint_text(str(header.path), classify_header(header)))
    return EXIT_BAD_INPUT


def _as_checkpoint(
    header: SafetensorsHeader,
    args: argparse.Namespace,
    json_dest: Path | None,
    csv_dest: Path | None,
) -> int | None:
    """The exit code of the checkpoint analysis; None when the file is a LoRA."""
    try:
        analysis = analyze_checkpoint(
            header,
            read_weights=not args.header_only,
            progress=byte_progress(sys.stderr, "analyze"),
        )
    except LoraNotCheckpoint:
        return None
    except NotAnimaModel:
        return _not_checkpoint(header)
    finally:
        clear_progress(sys.stderr)
    print_lines(analysis_lines(analysis, weights_read=not args.header_only))
    if args.heatmap:
        print_heatmaps(lambda: [heatmap_from_checkpoint(analysis)])
    print_lines(_write_files(analysis, json_dest, csv_dest))
    if analysis.rejection is not None:
        text = f"{analysis.file_name!r}: {analysis.rejection.message}"
        print_error(text, group="not-anima")  # the structure check refused the file
        return EXIT_BAD_INPUT
    return EXIT_OK


def _is_checkpoint_report(report: FileReport) -> bool:
    """True for a file that the header shows to be an Anima checkpoint: a usable or a broken one,
    or one of a generation this version does not support (a LoRA past the last supported block
    shares that kind but has a group of its own)."""
    if report.kind in _CHECKPOINT_KINDS:
        return True
    return report.kind is FileKind.UNSUPPORTED_GENERATION and not report.group.startswith(
        _UNSUPPORTED_LORA_GROUP
    )


def _try_lora_first(report: FileReport) -> bool:
    return report.kind in _LORA_KINDS


def _analyze(args: argparse.Namespace) -> int:
    json_dest = None if args.json is None else check_json_destination(args.json)
    csv_dest = None if args.csv is None else check_csv_destination(args.csv)
    header = read_header(args.file)
    report = classify_header(header)
    if args.source_blocks is not None and _is_checkpoint_report(report):
        print_error(_SOURCE_BLOCKS_REFUSED.format(name=safe_text(str(header.path))))
        return EXIT_BAD_INPUT
    run_lora = partial(analyze_lora_file, header, args, json_dest, csv_dest)
    run_checkpoint = partial(_as_checkpoint, header, args, json_dest, csv_dest)
    primary, other = (
        (run_lora, run_checkpoint)
        if _try_lora_first(report)
        else (
            run_checkpoint,
            run_lora,
        )
    )
    code = primary()
    if code is None:  # the header and the analysis disagree: the analysis decides
        code = other()
    return _not_checkpoint(header) if code is None else code


def run_analyze(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    return guarded(lambda: _analyze(args), cancelled="Analysis cancelled; nothing was written.")
