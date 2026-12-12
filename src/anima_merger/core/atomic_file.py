"""Write a binary file without ever leaving a half-written result, and find what a crash left.

The destination is checked first (`check_destination`). The bytes go to a temporary file in the
same folder, created exclusively (O_EXCL, never through a link) with the default permissions (the
system umask applies, as for any file the user creates), flushed and synced, then published:
without `overwrite` by a hard link that fails if the destination exists (no check-then-act race),
with `overwrite` by an atomic rename. Where the file system has no hard links, the publish falls
back to an existence check followed by a rename: another program that creates the destination in
that tiny gap would be overwritten. Just before publishing, the partial is compared (device and
inode, not a link) with the file that was created, so one swapped in during the write is refused.
The temporary file is removed on every outcome, and the folder is synced at the end so that a
system crash cannot lose a file that was reported as done.

Name of the temporary file: `<name>.<16 hex>.partial`, for example
`model.safetensors.ab12cd34ef567890.partial`. It is deliberately visible (no leading dot): a merge
of a 4 GB model that is killed or loses power must not leave a huge invisible file that silently
eats the disk. The random part keeps it unique, so a leftover never blocks a later write, and
`leftover_partials` lets a caller tell the user about the ones that remain.

Text and CSV writers live in core/safe_write.py, built on `write_atomic`.
"""

import contextlib
import errno
import io
import os
import secrets
import stat
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message
from anima_merger.core.run_notes import note_written

PARTIAL_SUFFIX = ".partial"
_TOKEN_BYTES = 8
_TOKEN_CHARS = 2 * _TOKEN_BYTES
# What the partial name adds to the target name: "." + token + ".partial" (25 bytes).
_PARTIAL_OVERHEAD = 1 + _TOKEN_CHARS + len(PARTIAL_SUFFIX)
_BUFFER_SIZE = 1 << 20
_HEX_DIGITS = frozenset("0123456789abcdef")
_DEFAULT_NAME_MAX = 255  # bytes, the limit of most Linux and macOS file systems
DEFAULT_PERMISSIONS = 0o666  # reduced by the umask when the file is created
_CREATE = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
# Folder sync is "not possible here" (not a failure) with these errors: the file system does not
# support it, or the folder may be written to but not opened (EACCES).
_SYNC_UNSUPPORTED = frozenset({errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EACCES})
# Publishing falls back to a rename only when hard links are not available here. EACCES is in the
# list because the partial was just created, so the folder is writable: if the rename cannot work
# either, it fails with its own clear error. ENOSPC, EIO, EROFS and the like are real failures.
_NO_HARD_LINKS = frozenset(
    {
        errno.EPERM,
        errno.ENOTSUP,
        errno.EOPNOTSUPP,
        errno.EXDEV,
        errno.EMLINK,
        errno.ENOSYS,
        errno.EACCES,
    }
)
_LINK_OPTIONS: dict[str, bool] = (
    {"follow_symlinks": False} if os.link in os.supports_follow_symlinks else {}
)


class SafeWriteError(AnimaMergerError):
    """The file could not be written; the message says why and what to do."""


def check_destination(
    dest: str | os.PathLike[str],
    *,
    overwrite: bool,
    suffix: str,
    overwrite_offered: bool = False,
) -> Path:
    """The absolute path of `dest` if a file may be written there, else SafeWriteError.

    The name must end in `suffix` (case-insensitive), the folder must exist, and the destination
    must be a regular file (accepted only with `overwrite`) or not exist yet. Nothing is created.

    The path is made absolute with `os.path.abspath`, which removes `..` lexically: `link/../x`
    means the folder above `link` as written, not the folder above the link's target.

    `overwrite_offered` says that the caller has an option to overwrite (a flag or a checkbox);
    it only changes the advice of the "already exists" error (see `exists_error`).
    """
    path = Path(os.path.abspath(dest))
    if path.suffix.lower() != suffix.lower():
        raise SafeWriteError(
            message(
                path,
                f"the file name must end in {suffix}",
                f"Choose a name like output{suffix} (model files are never overwritten)",
            )
        )
    _check_name_length(path, extra=0)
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
        raise exists_error(path, overwrite_offered=overwrite_offered)
    return path


MODEL_SUFFIX = ".safetensors"


def exists_error(path: Path, *, overwrite_offered: bool = False) -> SafeWriteError:
    """The file exists. Model files (`.safetensors`) are never overwritten, by any command, so
    their advice never offers overwriting. For other files the advice is neutral ("Choose
    another name"), and offers overwriting only when `overwrite_offered` says the caller has an
    option for it (the CSV of `inspect` has `--overwrite`; the other commands have none)."""
    if path.suffix.lower() == MODEL_SUFFIX:
        advice = "Choose another name: models are never overwritten"
    elif overwrite_offered:
        advice = "Choose another name or allow overwriting it"
    else:
        advice = "Choose another name"
    return SafeWriteError(message(path, "the file already exists", advice))


def check_folder_writable(path: Path) -> None:
    """Refuse a destination whose folder the program may not write to (`os.access`).

    An early warning only: permissions can change, and some file systems answer wrongly (network
    shares, ACLs), so the real write stays authoritative and its own errors are the final word.
    Its use is to say "not writable" before minutes of work, and in a `--check` that creates
    nothing.
    """
    folder = path.parent
    if not os.access(folder, os.W_OK | os.X_OK):
        raise SafeWriteError(
            message(
                path,
                "the destination folder is not writable (no permission, or a read-only folder "
                "or disk)",
                "Choose another folder, or fix its permissions",
            )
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


def _name_max(folder: Path) -> int:
    """The longest file name, in bytes, the folder's file system accepts (255 if unknown)."""
    pathconf = getattr(os, "pathconf", None)
    if pathconf is None:
        return _DEFAULT_NAME_MAX
    try:
        return int(pathconf(folder, "PC_NAME_MAX"))
    except (OSError, ValueError):
        return _DEFAULT_NAME_MAX


def _check_name_length(target: Path, *, extra: int) -> None:
    """Refuse a name that, with `extra` bytes added, exceeds the file system's name limit.

    The name itself over the limit is reported as such; a name that fits only without the
    temporary file's suffix (about 25 bytes, `_PARTIAL_OVERHEAD`) is reported with that cause.
    There is no shorter form of the partial name: the user shortens the file name.
    """
    limit = _name_max(target.parent)
    length = len(os.fsencode(target.name))
    if length > limit:
        raise SafeWriteError(
            message(
                target,
                f"the file name is too long ({length} bytes, the file system allows {limit})",
                "Choose a shorter file name",
            )
        )
    if length + extra > limit:
        raise SafeWriteError(
            message(
                target,
                f"the file name is too long: the temporary file used while writing adds "
                f"{extra} bytes to it and the result would exceed the {limit} bytes the "
                "file system allows",
                "Choose a shorter file name (at least 25 bytes shorter than the limit)",
            )
        )


def check_partial_name_length(target: Path) -> None:
    """Refuse a file name that fits the file system only without the `.partial` file the writer
    makes beside it (SafeWriteError); `check_destination` checks the name alone."""
    _check_name_length(target, extra=_PARTIAL_OVERHEAD)


def _partial_path(target: Path) -> Path:
    """A fresh unique `<name>.<16 hex>.partial` beside `target`, or SafeWriteError if too long."""
    _check_name_length(target, extra=_PARTIAL_OVERHEAD)
    return target.with_name(f"{target.name}.{secrets.token_hex(_TOKEN_BYTES)}{PARTIAL_SUFFIX}")


class _RawFile(io.FileIO):
    """The unbuffered file under the output handle (a named type for the raw layer)."""


class _OutputHandle(io.BufferedWriter):
    """The binary handle given to `fill`: its own write and flush failures are disk errors.

    An OSError from `write` or `flush` is the output disk's fault (full disk, I/O error), so it
    becomes a SafeWriteError with the plain message. This is where a full disk is most likely
    found (inside `fill`, while a model is written), and it keeps other OSErrors raised by `fill`
    (reading a source file) from being blamed on the output.
    """

    def __init__(self, raw: _RawFile, target: Path) -> None:
        super().__init__(raw, _BUFFER_SIZE)
        self._target = target

    def write(self, buffer: "ReadableBuffer", /) -> int:
        try:
            return super().write(buffer)
        except OSError as exc:
            raise _io_error(self._target, exc) from exc

    def flush(self) -> None:
        try:
            super().flush()
        except OSError as exc:
            raise _io_error(self._target, exc) from exc

    def abandon(self) -> None:
        """Close the file WITHOUT flushing: what is still buffered is dropped on purpose.

        Used when the write failed or was cancelled, so that a second disk error while flushing
        can never replace the original exception.
        """
        with contextlib.suppress(OSError):
            self.raw.close()


def _create_partial(target: Path, mode: int) -> tuple[Path, _OutputHandle]:
    """A new, empty, uniquely named temporary file beside `target`, open for writing."""
    partial = _partial_path(target)
    try:
        fd = os.open(partial, _CREATE, mode)
    except OSError as exc:
        raise _io_error(target, exc) from exc
    raw: _RawFile | None = None
    try:
        raw = _RawFile(fd, "wb")
        return partial, _OutputHandle(raw, target)
    except BaseException as exc:
        with contextlib.suppress(OSError):  # best-effort, the real error is raised below
            if raw is None:
                os.close(fd)
            else:
                raw.close()
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise _io_error(target, exc) from exc
        raise


def _publish(
    partial: Path, target: Path, *, overwrite: bool, overwrite_offered: bool = False
) -> None:
    if overwrite:
        os.replace(partial, target)
        return
    try:
        os.link(partial, target, **_LINK_OPTIONS)
    except FileExistsError as exc:
        raise exists_error(target, overwrite_offered=overwrite_offered) from exc
    except OSError as exc:
        if exc.errno not in _NO_HARD_LINKS:
            raise
        # No hard links here: check, then rename (a small race with other programs).
        if os.path.lexists(target):
            raise exists_error(target, overwrite_offered=overwrite_offered) from None
        os.replace(partial, target)


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _check_partial_unchanged(partial: Path, target: Path, created: tuple[int, int]) -> None:
    """Refuse to publish if the partial is no longer the file this run created.

    Writing a large model takes minutes, and someone who can write in the folder could replace
    the partial with a link or another file. The link or rename would then publish that instead.
    """
    try:
        info = os.lstat(partial)
    except OSError:
        info = None
    if info is None or not stat.S_ISREG(info.st_mode) or _identity(info) != created:
        raise SafeWriteError(
            message(
                target,
                "the temporary file was replaced while it was being written, so nothing was "
                "published",
                "Check who else can write in this folder, then write the file again",
            )
        )


class PublishedSyncError(SafeWriteError):
    """The file was published, but the folder could not be synced to disk afterwards.

    The file is in place (the error says it may not survive a crash); a caller that rolls its
    outputs back must remove it like any other.
    """


def _sync_error(target: Path, exc: OSError) -> PublishedSyncError:
    reason = exc.strerror or str(exc)
    return PublishedSyncError(
        message(
            target,
            f"the file was written, but it may not be safe after a crash or a power loss: the "
            f"folder could not be synced to disk ({reason})",
            "Check the disk and, before relying on the file, make sure it is complete (for "
            "example by inspecting it); write it again if in doubt",
        )
    )


def _sync_folder(target: Path) -> None:
    """Sync the folder of `target` so the published name survives a system crash.

    A file system or platform that cannot sync folders (EINVAL, ENOTSUP, no directory
    descriptors) is not an error. Any other failure raises SafeWriteError: the file is already
    published and stays in place, but the message says it may be lost after a crash.
    """
    flag = getattr(os, "O_DIRECTORY", None)
    if flag is None:
        return
    try:
        fd = os.open(target.parent, os.O_RDONLY | flag)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno in _SYNC_UNSUPPORTED:
            return
        raise _sync_error(target, exc) from exc


def _finish(
    handle: _OutputHandle,
    partial: Path,
    target: Path,
    created: tuple[int, int],
    *,
    overwrite: bool,
    overwrite_offered: bool,
) -> None:
    """Flush, sync, close and publish; an OSError here is a failure of the output disk."""
    try:
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        _check_partial_unchanged(partial, target, created)
        _publish(partial, target, overwrite=overwrite, overwrite_offered=overwrite_offered)
    except OSError as exc:
        raise _io_error(target, exc) from exc


def write_atomic(
    target: Path,
    fill: Callable[[BinaryIO], None],
    *,
    overwrite: bool,
    overwrite_offered: bool = False,
    mode: int = DEFAULT_PERMISSIONS,
) -> Path:
    """Write what `fill(handle)` produces to `target` (already checked) and publish it.

    `mode` is the permission of the new file (reduced by the umask), for example 0o600.

    Which errors mean what:
    - `handle.write` and `handle.flush` failing (full disk, I/O error) raise SafeWriteError, as do
      the sync, the close and the publish.
    - Any other exception raised inside `fill` propagates unchanged: this includes an OSError
      from reading a source file (the output disk is not to blame) and `core.jobs.Cancelled`.
    On every failure the temporary file is removed, nothing is published and the buffered bytes
    are dropped without flushing, so a second disk error never replaces the first exception.

    Removing the temporary file is best-effort: if it fails (for example after the hard link
    published the file) no error is raised for a successful write, and `leftover_partials` finds
    the file later. The folder sync after publishing may still raise SafeWriteError (see
    `_sync_folder`); the published file stays in place then.
    """
    partial, handle = _create_partial(target, mode)
    try:
        created = _identity(os.fstat(handle.fileno()))
        fill(handle)
        _finish(
            handle,
            partial,
            target,
            created,
            overwrite=overwrite,
            overwrite_offered=overwrite_offered,
        )
    finally:
        handle.abandon()  # no flush; a no-op once `_finish` has closed the file
        with contextlib.suppress(OSError):  # best-effort cleanup, the real error is raised
            partial.unlink(missing_ok=True)
    note_written(target)  # published: the History lists it even if the folder sync fails
    _sync_folder(target)
    return target


def _is_partial_of(name: str, target_name: str) -> bool:
    prefix = f"{target_name}."
    if not name.startswith(prefix) or not name.endswith(PARTIAL_SUFFIX):
        return False
    token = name[len(prefix) : len(name) - len(PARTIAL_SUFFIX)]
    return len(token) == _TOKEN_CHARS and _HEX_DIGITS.issuperset(token)


def leftover_partials(target: Path) -> tuple[Path, ...]:
    """Sorted partial files that earlier interrupted runs left beside `target`.

    The folder is listed and the names compared exactly (`<name>.<16 hex>.partial`): the target
    name may contain glob characters, so no globbing is used. Only regular files count. Nothing is
    deleted, because a partial may belong to a run that is still going: the caller decides.

    A folder that does not exist has no leftovers: the result is empty. A folder that exists
    but cannot be read raises SafeWriteError (what is wrong and what to do).
    """
    folder = target.parent
    try:
        with os.scandir(folder) as entries:
            found = [
                folder / entry.name
                for entry in entries
                if _is_partial_of(entry.name, target.name) and entry.is_file(follow_symlinks=False)
            ]
    except (FileNotFoundError, NotADirectoryError):
        return ()
    except OSError as exc:
        reason = exc.strerror or str(exc)
        raise SafeWriteError(
            message(
                folder,
                f"the folder could not be read to look for unfinished files ({reason})",
                "Check that you have permission to read the folder, then try again",
            )
        ) from exc
    return tuple(sorted(found))
