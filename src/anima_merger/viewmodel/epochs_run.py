"""The epochs mode's work, off the window's thread (no Qt): compare the epochs of one LoRA, make
the map of their shares per block, word the summary, and save the result as JSON or CSV.

The core is called directly, as decided in M4.0 for reads (the comparison writes nothing). The
inputs are read and measured by the same functions as `compat --epochs` (`cli_compat_epochs`:
the epochs of a folder or the files given, the options given once for every epoch, the message
when the options set every module to zero). The report is the text of the command, in English as
the other texts of the core are for now; the map, the summary and the names of the order are
translated. An error of the core is raised as it is, `Cancelled` when the user stopped.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_compat_epochs import epochs_request, measure_epochs, weights_change_something
from anima_merger.cli_compat_epochs_csv import EPOCHS_COLUMNS, epochs_rows
from anima_merger.cli_compat_epochs_format import epochs_lines
from anima_merger.core.analyze_export import (
    check_csv_destination,
    check_json_destination,
    write_csv,
    write_json,
)
from anima_merger.core.compat_epochs_export import epochs_document
from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.heatmap import heatmap_from_epochs
from anima_merger.heatmap.build_epochs import epoch_labels
from anima_merger.heatmap.errors import InvalidHeatmapData, NothingToMap
from anima_merger.heatmap.model import Heatmap
from anima_merger.i18n import N_, t, tn
from anima_merger.viewmodel.epochs_form import EpochsForm, epoch_options, epoch_paths

_ORDER_WORDS = {
    "ss_epoch": N_("the epoch numbers the files record"),
    "ss_steps": N_("the step counts the files record"),
    "file_suffix": N_("the numbers at the end of the file names"),
    "given_order": N_("the order you gave, because the files do not say it"),
}


@dataclass(frozen=True)
class EpochsResult:
    report: EpochsReport
    training: str | None
    lines: tuple[str, ...]
    labels: tuple[str, ...]  # the label of each epoch, as in the report
    heatmap: Heatmap | None
    no_map: str  # why there is no map, or ""


def _map(report: EpochsReport) -> tuple[Heatmap | None, str]:
    try:
        return heatmap_from_epochs(report), ""
    except (NothingToMap, InvalidHeatmapData) as problem:
        return None, str(problem)


def compare_epoch_files(
    form: EpochsForm,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> EpochsResult:
    """Compare the epochs of `form` (checked first by `epochs_form.validate_form`)."""
    options = epoch_options(form)
    paths = tuple(Path(os.path.abspath(path)) for path in epoch_paths(form))
    base = Path(os.path.abspath(form.base.strip())) if form.base.strip() else None
    request, training = epochs_request(paths, options, base)
    report = measure_epochs(request, options, progress=progress, cancel=cancel)
    lines = epochs_lines(report, training, weighted=weights_change_something(request))
    heatmap, no_map = _map(report)
    return EpochsResult(report, training, tuple(lines), epoch_labels(report), heatmap, no_map)


def order_text(report: EpochsReport) -> str:
    """How the order of the epochs was decided, in the language of the window."""
    if report.criterion not in _ORDER_WORDS:
        return report.criterion
    return t(_ORDER_WORDS[report.criterion])


def summary_text(result: EpochsResult) -> str:
    """The headline of a comparison: how many epochs, the order used, the signs and the
    candidates."""
    report = result.report
    return " ".join(
        (
            tn(
                "The comparison of {count} epoch is done, in the order of {order}.",
                "The comparison of {count} epochs is done, in the order of {order}.",
                len(report.epochs),
                order=order_text(report),
            ),
            tn(
                "{count} sign of overcooking",
                "{count} signs of overcooking",
                len(report.signals),
            )
            + ", "
            + tn(
                "{count} epoch worth a preview.",
                "{count} epochs worth a preview.",
                len(report.candidates),
            ),
            t("Nothing was written. The report is in English."),
        )
    )


def save_json(result: EpochsResult, dest: str) -> Path:
    """Write the whole report as JSON to a new file `dest`; refused when it exists."""
    path = check_json_destination(Path(os.path.abspath(dest.strip())))
    return write_json(epochs_document(result.report), path)


def save_csv(result: EpochsResult, dest: str) -> Path:
    """Write one row per epoch and scope as CSV to a new file `dest`; refused when it exists."""
    path = check_csv_destination(Path(os.path.abspath(dest.strip())))
    return write_csv(EPOCHS_COLUMNS, epochs_rows(result.report), path)
