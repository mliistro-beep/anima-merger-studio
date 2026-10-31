"""check_csv_destination: is this a file name the CSV export may use? Nothing is created.

Checked early, before the (possibly long) inspection starts, and again by `write_csv`. The
export never overwrites a model file and never follows a link: the name must end in `.csv`,
the folder must exist, and the destination must be a regular file or not exist yet. The checks
live in core/safe_write.py, shared with the block map outputs.
"""

import os
from pathlib import Path

from anima_merger.core.safe_write import DEFAULT_SUFFIX, SafeWriteError, check_destination

CSV_SUFFIX = DEFAULT_SUFFIX
CsvExportError = SafeWriteError


def check_csv_destination(dest: str | os.PathLike[str], *, overwrite: bool) -> Path:
    """The absolute path of `dest` if the export may write there, else CsvExportError.

    An existing file is accepted only with `overwrite`.
    """
    return check_destination(dest, overwrite=overwrite, suffix=CSV_SUFFIX)
