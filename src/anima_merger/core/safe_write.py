"""Write a table or a text file without ever leaving a half-written result.

Shared by the CSV export of `inspect` and by the block map outputs. Format of the tables: UTF-8
without BOM, comma separated, minimal quoting, `\\r\\n` line ends (the default of the csv module,
which spreadsheets and `csv.reader` read back).

The safe publishing itself (exclusive visible partial file, sync, hard link or atomic rename,
cleanup, folder sync) lives in core/atomic_file.py; here a text wrapper over its binary handle
adds the UTF-8 encoding. The error type and the destination checks are re-exported so that the
callers of this module need nothing else.
"""

import codecs
import csv
import io
import os
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import BinaryIO, TextIO

from anima_merger.core.atomic_file import (
    DEFAULT_PERMISSIONS,
    SafeWriteError,
    check_not_protected,
    exists_error,
    write_atomic,
)
from anima_merger.core.atomic_file import check_destination as _check_destination
from anima_merger.core.messages import message

__all__ = [
    "DEFAULT_SUFFIX",
    "SafeWriteError",
    "check_destination",
    "check_not_protected",
    "exists_error",
    "publish_checked",
    "write_csv_rows",
    "write_text_file",
]

DEFAULT_SUFFIX = ".csv"


def check_destination(
    dest: str | os.PathLike[str],
    *,
    overwrite: bool,
    suffix: str = DEFAULT_SUFFIX,
    overwrite_offered: bool = False,
) -> Path:
    """`atomic_file.check_destination` with `.csv` as the default suffix."""
    return _check_destination(
        dest, overwrite=overwrite, suffix=suffix, overwrite_offered=overwrite_offered
    )


class _OutputNotEncodable(Exception):
    """Raised by the encoder of the output itself (see `_refuse_to_encode`)."""


def _refuse_to_encode(exc: UnicodeError) -> tuple[str, int]:
    """Codec error handler of the output encoder: only this path raises `_OutputNotEncodable`.

    A UnicodeError raised anywhere else (for example by a rows generator that decodes a file
    name) is not an encoding failure of the output and is never reported as one.
    """
    raise _OutputNotEncodable from exc


_ERROR_HANDLER = "anima_merger_output_strict"
codecs.register_error(_ERROR_HANDLER, _refuse_to_encode)


def _encoding_error(path: Path) -> SafeWriteError:
    return SafeWriteError(
        message(
            path,
            "the content could not be encoded as UTF-8 text (a file name or a message has "
            "characters that cannot be saved)",
            "Rename the files that have unusual characters in their names and try again",
        )
    )


def publish_checked(
    target: Path,
    fill: Callable[[TextIO], None],
    *,
    overwrite: bool,
    overwrite_offered: bool = False,
    mode: int = DEFAULT_PERMISSIONS,
) -> Path:
    """Write what `fill(handle)` produces to `target` (already checked) and publish it.

    Raises SafeWriteError for a failure of the output disk or text that the output cannot
    encode. Any other exception raised by `fill` (a source that fails, `Cancelled`, a `csv.Error`
    about a malformed row, which is a bug of the caller and not an output problem) propagates
    unchanged. Nothing is left behind on failure.
    """

    def fill_binary(handle: BinaryIO) -> None:
        text = io.TextIOWrapper(handle, encoding="utf-8", errors=_ERROR_HANDLER, newline="")
        fill(text)
        # Success only: flush the pending text and detach, so closing the wrapper later does not
        # close the binary handle. On failure nothing is flushed: write_atomic drops the buffers.
        text.flush()
        text.detach()

    try:
        return write_atomic(
            target,
            fill_binary,
            overwrite=overwrite,
            overwrite_offered=overwrite_offered,
            mode=mode,
        )
    except _OutputNotEncodable as exc:
        raise _encoding_error(target) from exc.__cause__


def write_csv_rows(
    rows: Iterable[Sequence[str]],
    dest: str | os.PathLike[str],
    *,
    overwrite: bool,
    protected: Iterable[Path],
    suffix: str = DEFAULT_SUFFIX,
    overwrite_offered: bool = False,
) -> Path:
    """Write `rows` as CSV to `dest` and return its absolute path.

    `rows` is consumed while writing (it may be a generator). A `protected` file is never
    overwritten. Raises SafeWriteError; nothing is left behind on failure.
    """
    target = check_destination(
        dest, overwrite=overwrite, suffix=suffix, overwrite_offered=overwrite_offered
    )
    check_not_protected(target, protected)
    return publish_checked(
        target,
        lambda handle: csv.writer(handle).writerows(rows),
        overwrite=overwrite,
        overwrite_offered=overwrite_offered,
    )


def _write(handle: TextIO, text: str) -> None:
    handle.write(text)


def write_text_file(
    text: str,
    dest: str | os.PathLike[str],
    *,
    suffix: str,
    overwrite: bool,
    protected: Iterable[Path] = (),
    overwrite_offered: bool = False,
    mode: int = DEFAULT_PERMISSIONS,
) -> Path:
    """Write `text` (UTF-8, as is) to `dest` and return its absolute path."""
    target = check_destination(
        dest, overwrite=overwrite, suffix=suffix, overwrite_offered=overwrite_offered
    )
    check_not_protected(target, protected)
    return publish_checked(
        target,
        lambda handle: _write(handle, text),
        overwrite=overwrite,
        overwrite_offered=overwrite_offered,
        mode=mode,
    )
