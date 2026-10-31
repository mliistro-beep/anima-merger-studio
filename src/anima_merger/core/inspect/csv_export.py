"""write_csv: save the inspection as a CSV file without ever leaving a half-written result.

Format: UTF-8 without BOM, comma separated, minimal quoting, `\\r\\n` line ends (the default of
the csv module, which spreadsheets and `csv.reader` read back). The rows are in csv_rows.py.

The destination is checked before anything is written (csv_destination.py). The text goes to a
temporary file in the same folder, named `.<name>.<random>.partial`, created exclusively with the
default permissions (the system umask applies, as for any file the user creates), flushed and
synced, then published: without `overwrite` by a hard link that fails if the destination exists
(no check-then-act race), with `overwrite` by an atomic rename. Where the file system has no hard
links, the publish falls back to an existence check followed by a rename: another program that
creates the destination in that tiny gap would be overwritten. The temporary file is removed on
every outcome. Its name is unique, so a leftover of a killed run never blocks a later export.
"""

import contextlib
import csv
import os
import secrets
from pathlib import Path
from typing import TextIO

from anima_merger.core.inspect.csv_destination import (
    CsvExportError,
    check_csv_destination,
    exists_error,
)
from anima_merger.core.inspect.csv_rows import csv_rows
from anima_merger.core.inspect.report import InspectResult
from anima_merger.core.messages import message

_PARTIAL_SUFFIX = ".partial"
_TOKEN_BYTES = 8
_PERMISSIONS = 0o666  # reduced by the umask when the file is created
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)


def _checked_not_inspected(result: InspectResult, path: Path) -> None:
    inspected = {report.path.resolve() for report in result.reports}
    if path.resolve() in inspected:
        raise CsvExportError(
            message(
                path,
                "the destination is one of the inspected files",
                "Choose another name: the files being inspected are never overwritten",
            )
        )


def _io_error(path: Path, exc: OSError) -> CsvExportError:
    reason = exc.strerror or str(exc)
    return CsvExportError(
        message(
            path,
            f"the file could not be written ({reason})",
            "Check that the disk has free space and that you have permission to write in "
            "the folder, then try again",
        )
    )


def _encoding_error(path: Path) -> CsvExportError:
    return CsvExportError(
        message(
            path,
            "the table could not be encoded as UTF-8 text (a file name or a message has "
            "characters that cannot be saved)",
            "Rename the files that have unusual characters in their names and try again",
        )
    )


def _create_partial(target: Path) -> tuple[Path, TextIO]:
    """A new, empty, uniquely named temporary file beside `target`, open for writing."""
    partial = target.with_name(f".{target.name}.{secrets.token_hex(_TOKEN_BYTES)}{_PARTIAL_SUFFIX}")
    try:
        fd = os.open(partial, _CREATE, _PERMISSIONS)
    except OSError as exc:
        raise _io_error(target, exc) from exc
    return partial, os.fdopen(fd, "w", encoding="utf-8", newline="")


def _publish(partial: Path, target: Path, *, overwrite: bool) -> None:
    if overwrite:
        os.replace(partial, target)
        return
    try:
        os.link(partial, target)
    except FileExistsError as exc:
        raise exists_error(target) from exc
    except OSError:
        # No hard links here: check, then rename (a small race with other programs).
        if os.path.lexists(target):
            raise exists_error(target) from None
        os.replace(partial, target)


def write_csv(
    result: InspectResult, dest: str | os.PathLike[str], *, overwrite: bool = False
) -> Path:
    """Write the inspection as CSV to `dest` and return its absolute path.

    Raises CsvExportError for a bad destination, an existing file without `overwrite`, text that
    cannot be encoded or a file system failure. Nothing is left behind on failure.
    """
    target = check_csv_destination(dest, overwrite=overwrite)
    _checked_not_inspected(result, target)
    partial, handle = _create_partial(target)
    try:
        with handle:
            csv.writer(handle).writerows(csv_rows(result))
            handle.flush()
            os.fsync(handle.fileno())
        _publish(partial, target, overwrite=overwrite)
    except OSError as exc:
        raise _io_error(target, exc) from exc
    except (UnicodeError, csv.Error) as exc:
        raise _encoding_error(target) from exc
    finally:
        with contextlib.suppress(OSError):  # best-effort cleanup, the real error is raised
            partial.unlink(missing_ok=True)
    return target
