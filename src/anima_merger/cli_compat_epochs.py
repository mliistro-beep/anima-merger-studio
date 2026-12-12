"""The `anima-merger compat --epochs` command: how the epochs of one LoRA differ from each other.

Imported by `cli_compat` (which `cli` imports only when the command is used): the measures need
torch. Order of the run: check the destinations of --json and --csv (so a refused name stops the
run before any work), find the files (the epochs of a folder, or the files given), read their
headers, let the core recognize them (this fixes the generation they end in), read the block
weights against that generation, read the base header, measure (progress in bytes on the error
stream), print the report, then write the files. A result of any kind is exit code 0; files that
cannot be used, or a destination that is not valid, are exit code 1 with the message of the core;
Ctrl+C is exit code 130 and nothing is written. Nothing is ever overwritten.
"""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli import clear_progress, print_lines
from anima_merger.cli_compat_epochs_csv import EPOCHS_COLUMNS, epochs_rows
from anima_merger.cli_compat_epochs_format import epochs_lines
from anima_merger.cli_lora_entries import LoraInputError, base_header, read_entry, weighted_entry
from anima_merger.cli_lora_groups import EPOCH_OPTIONS_DEST, EpochOptions, LoraGroup
from anima_merger.cli_op_format import written_line
from anima_merger.cli_run import byte_progress, guarded, size_of
from anima_merger.core.analyze_export import (
    check_csv_destination,
    check_json_destination,
    write_csv,
    write_json,
)
from anima_merger.core.analyze_types import shown_name
from anima_merger.core.compat_epochs import compare_epochs
from anima_merger.core.compat_epochs_export import epochs_document
from anima_merger.core.compat_epochs_files import find_epoch_files
from anima_merger.core.compat_epochs_meta import read_epoch_meta
from anima_merger.core.compat_epochs_prepare import prepare_epochs
from anima_merger.core.compat_epochs_request import EpochsRequest
from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.compat_errors import NoModulesMeasured
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.core.lora_delta_weight import effective_weight


@dataclass(frozen=True)
class _Epochs:
    """The files to compare and the name of the training when the folder said it."""

    paths: tuple[Path, ...]
    training: str | None


def _find(paths: Sequence[Path]) -> _Epochs:
    """The epoch files: those of the folder when one folder was given, else the files given."""
    if len(paths) == 1:
        group = find_epoch_files(paths[0])
        return _Epochs(tuple(header.path for header in group.headers), group.name)
    return _Epochs(tuple(paths), None)


def _training_name(request: EpochsRequest, from_folder: str | None) -> str | None:
    """The name of the training: the one of the folder group, else the output name that every
    epoch shares."""
    if from_folder is not None:
        return from_folder
    names = {read_epoch_meta(item.header).output_name for item in request.epochs}
    shared = next(iter(names)) if len(names) == 1 else None
    return None if shared is None else shown_name(shared)


def epochs_request(
    paths: Sequence[Path], options: EpochOptions, base: Path | None
) -> tuple[EpochsRequest, str | None]:
    """The request with the block weights read for the generation the epochs end in, and the
    name of the training when it is known. Shared with the Compatibility page."""
    found = _find(paths)
    groups = tuple(
        LoraGroup(path, options.strength, options.weights, options.source_blocks)
        for path in found.paths
    )
    entries = tuple(read_entry(n, group) for n, group in enumerate(groups, start=1))
    first = prepare_epochs(entries)  # headers only: this tells the generation
    weighted = tuple(
        weighted_entry(n, entry, group, first)
        for n, (entry, group) in enumerate(zip(entries, groups, strict=True), start=1)
    )
    request = EpochsRequest(weighted, base_header(base))
    return request, _training_name(request, found.training)


def _dit_weights(request: EpochsRequest, *, with_strength: bool) -> list[float | None]:
    """The weight of every DiT module of every epoch: the block weights, times the strength when
    `with_strength` (None: the weights say the tensor is copied)."""
    loras = prepare_epochs(request.epochs).loras
    return [
        effective_weight(
            item.source.strength if with_strength else 1.0, item.source.weights, module.target
        )
        for item in loras
        for module in item.source.parsed.modules
    ]


def _options_zero_the_dit(request: EpochsRequest) -> bool:
    """True when the files have modules of the DiT and the strength and block weights set every
    one of them to zero."""
    weights = _dit_weights(request, with_strength=True)
    return bool(weights) and not any(weights)


def weights_change_something(request: EpochsRequest) -> bool:
    """True when the block weights are not 1 for every module of the DiT."""
    return any(weight != 1.0 for weight in _dit_weights(request, with_strength=False))


def _zeroing_problem(options: EpochOptions) -> str:
    """The message for options that leave nothing to compare: what is wrong and what to do."""
    if options.strength == 0:
        return (
            "--strength 0 sets every module of every epoch to zero, so there is nothing to "
            "compare. Give a strength other than 0 (the default is 1)"
        )
    return (
        f"--weights '{options.weights}' sets every module of the DiT of every epoch to zero, so "
        "there is nothing to compare. Change --weights so that some block keeps a weight above "
        "0, or leave --weights out"
    )


def measure_epochs(
    request: EpochsRequest,
    options: EpochOptions,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> EpochsReport:
    """Measure; when the core finds no module of the DiT and the options are why (they set every
    one to zero), say that instead of blaming the files. Shared with the Compatibility page."""
    try:
        return compare_epochs(request, progress=progress, cancel=cancel)
    except NoModulesMeasured as exc:
        if not _options_zero_the_dit(request):
            raise
        raise LoraInputError(_zeroing_problem(options)) from exc


def _measure(request: EpochsRequest, options: EpochOptions) -> EpochsReport:
    try:
        return measure_epochs(request, options, progress=byte_progress(sys.stderr, "epochs"))
    finally:
        clear_progress(sys.stderr)


def _write_files(report: EpochsReport, json_dest: Path | None, csv_dest: Path | None) -> list[str]:
    written = []
    if json_dest is not None:
        written.append(write_json(epochs_document(report), json_dest))
    if csv_dest is not None:
        written.append(write_csv(EPOCHS_COLUMNS, epochs_rows(report), csv_dest))
    return [
        written_line(
            path, size_of(path), label="CSV written" if path.suffix == ".csv" else "Written"
        )
        for path in written
    ]


def _compare(args: argparse.Namespace) -> int:
    json_dest = None if args.json is None else check_json_destination(args.json)
    csv_dest = None if args.csv is None else check_csv_destination(args.csv)
    options: EpochOptions = getattr(args, EPOCH_OPTIONS_DEST)
    request, training = epochs_request(args.epochs, options, args.base)
    report = _measure(request, options)
    print_lines(epochs_lines(report, training, weighted=weights_change_something(request)))
    print_lines(_write_files(report, json_dest, csv_dest))
    return 0


def run_compat_epochs(args: argparse.Namespace) -> int:
    """Run the epoch comparison for the parsed `args` and return the exit code."""
    return guarded(
        lambda: _compare(args), cancelled="Epoch comparison cancelled; nothing was written."
    )
