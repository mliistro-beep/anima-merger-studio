"""The `anima-merger compat` command: what happens when 2 to 8 LoRAs are used together.

Imported by `cli` only when the command is used: the measures need torch.

Order of the run: check the destinations of --json and --csv (so a refused name stops the run
before any work), read the headers and recognize the LoRAs (this fixes the generation they end
in), read the block weights against that generation, read the base checkpoint header, measure
(progress in bytes on the error stream), print the report, then write the files. Every light is a
result (exit code 0); LoRAs or a base that cannot be used are exit code 1 with the message of the
core; Ctrl+C is exit code 130 and nothing is written. Nothing is ever overwritten: the sources are
only read and the files of the report must be new.
"""

import argparse
import sys
from pathlib import Path

from anima_merger.cli import clear_progress, print_lines
from anima_merger.cli_compat_blocks import worst_pair
from anima_merger.cli_compat_csv import COMPAT_COLUMNS, compat_rows
from anima_merger.cli_compat_epochs import run_compat_epochs
from anima_merger.cli_compat_format import compat_lines
from anima_merger.cli_heatmap import print_heatmaps
from anima_merger.cli_lora_entries import base_header, read_entry, weighted_entry
from anima_merger.cli_lora_groups import GROUPS_DEST, LoraGroup
from anima_merger.cli_op_format import written_line
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.analyze_export import (
    check_csv_destination,
    check_json_destination,
    write_csv,
    write_json,
)
from anima_merger.core.compat import check_compatibility
from anima_merger.core.compat_export import compat_document
from anima_merger.core.compat_request import CompatRequest
from anima_merger.core.compat_types import CompatReport
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.lora_merge_request import LoraMergeRequest
from anima_merger.heatmap import Heatmap, heatmaps_from_pair


def _request(args: argparse.Namespace) -> CompatRequest:
    """The request with the block weights read for the generation the LoRAs end in."""
    groups: tuple[LoraGroup, ...] = getattr(args, GROUPS_DEST)
    entries = tuple(read_entry(n, group) for n, group in enumerate(groups, start=1))
    first = prepare_merge(LoraMergeRequest(entries))  # headers only: this tells the generation
    weighted = tuple(
        weighted_entry(n, entry, group, first)
        for n, (entry, group) in enumerate(zip(entries, groups, strict=True), start=1)
    )
    return CompatRequest(weighted, base_header(args.base))


def _measure(request: CompatRequest) -> CompatReport:
    try:
        return check_compatibility(request, progress=byte_progress(sys.stderr, "compat"))
    finally:
        clear_progress(sys.stderr)


def _write_files(report: CompatReport, json_dest: Path | None, csv_dest: Path | None) -> list[str]:
    written = []
    if json_dest is not None:
        written.append(write_json(compat_document(report), json_dest))
    if csv_dest is not None:
        written.append(write_csv(COMPAT_COLUMNS, compat_rows(report), csv_dest))
    return [
        written_line(
            path, size_of(path), label="CSV written" if path.suffix == ".csv" else "Written"
        )
        for path in written
    ]


def _pair_heatmaps(report: CompatReport, *, all_pairs: bool) -> list[Heatmap]:
    """The two maps of each pair the text report maps: the worst one, or every pair."""
    pairs = report.pairs if all_pairs else (worst_pair(report),)
    return [
        heatmap
        for pair in pairs
        for heatmap in heatmaps_from_pair(pair, blocks=report.target_blocks)
    ]


def _compat(args: argparse.Namespace) -> int:
    json_dest = None if args.json is None else check_json_destination(args.json)
    csv_dest = None if args.csv is None else check_csv_destination(args.csv)
    report = _measure(_request(args))
    print_lines(compat_lines(report, all_pairs=args.all_pairs, groups=getattr(args, GROUPS_DEST)))
    if args.heatmap:
        print_heatmaps(lambda: _pair_heatmaps(report, all_pairs=args.all_pairs))
    print_lines(_write_files(report, json_dest, csv_dest))
    return 0


def run_compat(args: argparse.Namespace) -> int:
    """Run the command for the parsed `args` and return the exit code."""
    if args.epochs is not None:
        return run_compat_epochs(args)
    return guarded(
        lambda: _compat(args), cancelled="Compatibility check cancelled; nothing was written."
    )
