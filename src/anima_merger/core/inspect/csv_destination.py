"""check_csv_destination: is this a file name the CSV export may use? Nothing is created.

Checked early, before the (possibly long) inspection starts, and again by `write_csv`. The
export never overwrites a model file and never follows a link: the name must end in `.csv`,
the folder must exist, and the destination must be a regular file or not exist yet.
"""

import os
from pathlib import Path

from anima_merger.core.messages import message

CSV_SUFFIX = ".csv"


class CsvExportError(ValueError):
    """The CSV could not be written; the message says why and what to do."""


def check_csv_destination(dest: str | os.PathLike[str], *, overwrite: bool) -> Path:
    """The absolute path of `dest` if the export may write there, else CsvExportError.

    An existing file is accepted only with `overwrite`.
    """
    path = Path(os.path.abspath(dest))
    if path.suffix.lower() != CSV_SUFFIX:
        raise CsvExportError(
            message(
                path,
                "the export file name must end in .csv",
                "Choose a name like census.csv (model files are never overwritten)",
            )
        )
    if not path.parent.is_dir():
        raise CsvExportError(
            message(
                path,
                "the destination folder does not exist or is not a folder",
                "Create the folder first or choose another one",
            )
        )
    if path.is_symlink():
        raise CsvExportError(
            message(path, "the destination is a link", "Choose a real file name, not a link")
        )
    if path.is_dir():
        raise CsvExportError(
            message(
                path,
                "the destination is a folder",
                "Add a file name ending in .csv to the folder path",
            )
        )
    if path.exists() and not path.is_file():
        raise CsvExportError(
            message(
                path,
                "the destination is not a regular file",
                "Choose a normal file name ending in .csv",
            )
        )
    if path.exists() and not overwrite:
        raise exists_error(path)
    return path


def exists_error(path: Path) -> CsvExportError:
    return CsvExportError(
        message(path, "the file already exists", "Choose another name or allow overwriting it")
    )
