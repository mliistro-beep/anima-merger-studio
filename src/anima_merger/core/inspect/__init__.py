"""Inspect model files from their headers: what each file is and whether the app can use it.

Pure core (no Qt), the basis of the `inspect` command and of the CSV export. Tensor weights are
never loaded.
"""

from anima_merger.core.inspect.classify import classify_header, inspect_file
from anima_merger.core.inspect.csv_destination import check_csv_destination
from anima_merger.core.inspect.csv_export import write_csv
from anima_merger.core.inspect.csv_rows import CSV_COLUMNS, csv_rows
from anima_merger.core.inspect.kinds import FileKind
from anima_merger.core.inspect.report import (
    CheckpointDetail,
    FileReport,
    InspectResult,
    LoraDetail,
    ReportFn,
)
from anima_merger.core.inspect.run import inspect_paths
from anima_merger.core.inspect.scan import InspectPathError

__all__ = [
    "CSV_COLUMNS",
    "CheckpointDetail",
    "FileKind",
    "FileReport",
    "InspectPathError",
    "InspectResult",
    "LoraDetail",
    "ReportFn",
    "check_csv_destination",
    "classify_header",
    "csv_rows",
    "inspect_file",
    "inspect_paths",
    "write_csv",
]
