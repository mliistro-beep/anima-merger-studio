"""Write a table or a text file without ever leaving a half-written result.

Shared by the CSV export of `inspect` and by the block map outputs. Format of the tables: UTF-8
without BOM, comma separated, minimal quoting, `\\r\\n` line ends (the default of the csv module,
which spreadsheets and `csv.reader` read back).

The destination is checked before anything is written. The text goes to a temporary file in the
same folder, named `.<name>.<random>.partial`, created exclusively with the default permissions
(the system umask applies, as for any file the user creates), flushed and synced, then published:
without `overwrite` by a hard link that fails if the destination exists (no check-then-act race),
with `overwrite` by an atomic rename. Where the file system has no hard links, the publish falls
back to an existence check followed by a rename: another program that creates the destination in
that tiny gap would be overwritten. The temporary file is removed on every outcome. Its name is
unique, so a leftover of a killed run never blocks a later write.
"""

import contextlib
import csv
import os
import secrets
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TextIO

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message

DEFAULT_SUFFIX = ".csv"
_PARTIAL_SUFFIX = ".partial"
_TOKEN_BYTES = 8
_PERMISSIONS = 0o666  # reduced by the umask when the file is created
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)


class SafeWriteError(AnimaMergerError):
    """The file could not be written; the message says why and what to do."""


def check_destination(
    dest: str | os.PathLike[str], *, overwrite: bool, suffix: str = DEFAULT_SUFFIX
) -> Path:
    """The absolute path of `dest` if a file may be written there, else SafeWriteError.

    The name must end in `suffix` (case-insensitive), the folder must exist, and the destination
    must be a regular file (accepted only with `overwrite`) or not exist yet. Nothing is created.
    """
    path = Path(os.path.abspath(dest))
    if path.suffix.lower() != suffix.lower():
        raise SafeWriteError(
            message(
                path,
                f"the export file name must end in {suffix}",
                f"Choose a name like census{suffix} (model files are never overwritten)",
            )
        )
    if not path.parent.is_dir():
        raise SafeWriteError(
            message(
                path,
                "the destination folder does not exist or is not a folder",
                "Create the folder first or choose another one",
            )
        )
    if path.is_symlink():
        raise SafeWriteError(
            message(path, "the destination is a link", "Choose a real file name, not a link")
        )
    if path.is_dir():
        raise SafeWriteError(
            message(
                path,
                "the destination is a folder",
                f"Add a file name ending in {suffix} to the folder path",
            )
        )
    if path.exists() and not path.is_file():
        raise SafeWriteError(
            message(
                path,
                "the destination is not a regular file",
                f"Choose a normal file name ending in {suffix}",
            )
        )
    if path.exists() and not overwrite:
        raise exists_error(path)
    return path


def exists_error(path: Path) -> SafeWriteError:
    return SafeWriteError(
        message(path, "the file already exists", "Choose another name or allow overwriting it")
    )


def check_not_protected(path: Path, protected: Iterable[Path]) -> None:
    """Refuse a destination that is one of the `protected` files (same file, links followed)."""
    for other in protected:
        if _same_file(path, other):
            raise SafeWriteError(
                message(
                    path,
                    "the destination is one of the inspected or input files",
                    "Choose another name: the files being read are never overwritten",
                )
            )


def _same_file(path: Path, other: Path) -> bool:
    if path.resolve() == other.resolve():
        return True
    try:
        return os.path.samefile(path, other)
    except OSError:  # one of them does not exist: they cannot be the same file
        return False


def _io_error(path: Path, exc: OSError) -> SafeWriteError:
    reason = exc.strerror or str(exc)
    return SafeWriteError(
        message(
            path,
            f"the file could not be written ({reason})",
            "Check that the disk has free space and that you have permission to write in "
            "the folder, then try again",
        )
    )


def _encoding_error(path: Path) -> SafeWriteError:
    return SafeWriteError(
        message(
            path,
            "the content could not be encoded as UTF-8 text (a file name or a message has "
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


def publish_checked(target: Path, fill: Callable[[TextIO], None], *, overwrite: bool) -> Path:
    """Write what `fill(handle)` produces to `target` (already checked) and publish it.

    Raises SafeWriteError for a file system failure or text that cannot be encoded. Nothing is
    left behind on failure.
    """
    partial, handle = _create_partial(target)
    try:
        with handle:
            fill(handle)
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


def write_csv_rows(
    rows: Iterable[Sequence[str]],
    dest: str | os.PathLike[str],
    *,
    overwrite: bool,
    protected: Iterable[Path],
    suffix: str = DEFAULT_SUFFIX,
) -> Path:
    """Write `rows` as CSV to `dest` and return its absolute path.

    `rows` is consumed while writing (it may be a generator). A `protected` file is never
    overwritten. Raises SafeWriteError; nothing is left behind on failure.
    """
    target = check_destination(dest, overwrite=overwrite, suffix=suffix)
    check_not_protected(target, protected)
    return publish_checked(
        target, lambda handle: csv.writer(handle).writerows(rows), overwrite=overwrite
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
) -> Path:
    """Write `text` (UTF-8, as is) to `dest` and return its absolute path."""
    target = check_destination(dest, overwrite=overwrite, suffix=suffix)
    check_not_protected(target, protected)
    return publish_checked(target, lambda handle: _write(handle, text), overwrite=overwrite)
