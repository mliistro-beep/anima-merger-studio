"""write_csv: save the inspection as a CSV file without ever leaving a half-written result.

The rows are in csv_rows.py. The destination is checked before anything is written
(csv_destination.py); the temporary file, the publish and the cleanup are the shared safe writer
of core/safe_write.py (UTF-8 without BOM, `\\r\\n` line ends, no overwrite without `overwrite`).
"""

import csv
import os
from collections.abc import Iterator
from pathlib import Path

from anima_merger.core.inspect.csv_destination import check_csv_destination
from anima_merger.core.inspect.csv_rows import csv_rows
from anima_merger.core.inspect.report import InspectResult
from anima_merger.core.messages import message
from anima_merger.core.safe_write import SafeWriteError, publish_checked


def _checked_not_inspected(result: InspectResult, path: Path) -> None:
    inspected = {report.path.resolve() for report in result.reports}
    if path.resolve() in inspected:
        raise SafeWriteError(
            message(
                path,
                "the destination is one of the inspected files",
                "Choose another name: the files being inspected are never overwritten",
            )
        )


def _rows(result: InspectResult) -> Iterator[tuple[str, ...]]:
    yield from csv_rows(result)  # built while writing, so a failure is a write failure


def write_csv(
    result: InspectResult, dest: str | os.PathLike[str], *, overwrite: bool = False
) -> Path:
    """Write the inspection as CSV to `dest` and return its absolute path.

    Raises SafeWriteError for a bad destination, an existing file without `overwrite`, text that
    cannot be encoded or a file system failure. Nothing is left behind on failure.
    """
    target = check_csv_destination(dest, overwrite=overwrite)
    _checked_not_inspected(result, target)
    return publish_checked(
        target,
        lambda handle: csv.writer(handle).writerows(_rows(result)),
        overwrite=overwrite,
        overwrite_offered=True,  # `inspect --csv` has --overwrite
    )
