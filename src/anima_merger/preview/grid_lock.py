"""`grid.lock`: one run at a time in the folder of a grid.

The file holds the PID and the host name of the run, as small JSON. It is created as a new file
(`O_EXCL`, never through a link, mode 0600) before anything else is written in the folder. A lock
whose process is gone (on this host) is stale and is replaced; a lock of a live process refuses
the run; a lock that cannot be read, is not a plain file or comes from another host is refused
with the name of the file. At the end the run removes only the lock it made.
"""

import json
import os
import socket
import stat
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message

GRID_LOCK = "grid.lock"
_MODE = 0o600
_MAX_BYTES = 4096
_NO_FOLLOW = getattr(os, "O_NOFOLLOW", 0)

PidAlive = Callable[[int], bool]
HostName = Callable[[], str]


class GridLockError(AnimaMergerError):
    """The lock of the folder cannot be taken or used; the message says what to do."""


class GridBusy(GridLockError):
    """Another run is working on the folder."""


@dataclass(frozen=True)
class GridLock:
    folder: Path
    made_folder: bool  # this run made the folder (so it removes it again if it stays empty)


def this_host() -> str:
    return socket.gethostname()


def pid_is_alive(pid: int) -> bool:
    """True when a process with this PID exists (signal 0 sends nothing)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # it exists, and belongs to someone else
        return True
    return True


def _busy(folder: Path, pid: int | None) -> GridBusy:
    who = "" if pid is None else f" (PID {pid})"
    return GridBusy(
        message(
            folder,
            f"another run is working on this folder{who}",
            "Wait for it to finish, or stop it, then run again",
        )
    )


def _unusable(path: Path, why: str) -> GridLockError:
    return GridLockError(
        message(
            path,
            f"the lock of this folder cannot be used ({why})",
            "Remove it if no other run is active on this folder, then run again",
        )
    )


def _read_bytes(path: Path) -> bytes:
    flags = os.O_RDONLY | _NO_FOLLOW | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise _unusable(path, "it is not a plain file")
        return os.read(descriptor, _MAX_BYTES + 1)
    finally:
        os.close(descriptor)


def _owner(path: Path) -> tuple[int, str] | None:
    """(pid, host) of the lock, None when there is none; GridLockError when it is unusable."""
    try:
        data = _read_bytes(path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise _unusable(path, error.strerror or "it cannot be read") from error
    try:
        stored = json.loads(data) if len(data) <= _MAX_BYTES else None
    except ValueError:
        stored = None
    pid = stored.get("pid") if isinstance(stored, dict) else None
    host = stored.get("host") if isinstance(stored, dict) else None
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 1 or not isinstance(host, str):
        raise _unusable(path, "it is damaged")
    return pid, host


def _live_pid(folder: Path, pid_alive: PidAlive, host: HostName) -> int | None:
    """The PID of the live run that holds the lock; None when there is no lock or it is stale."""
    path = folder / GRID_LOCK
    owner = _owner(path)
    if owner is None:
        return None
    pid, owner_host = owner
    if owner_host != host():
        raise _unusable(path, "it was made on another computer, so it cannot be checked")
    return pid if pid_alive(pid) else None


def live_owner(
    folder: Path, *, pid_alive: PidAlive = pid_is_alive, host: HostName = this_host
) -> int | None:
    """Without writing anything: the PID of a live run in `folder`, else None."""
    return _live_pid(folder, pid_alive, host)


def _make_folder(folder: Path, parents: bool) -> bool:
    """Make the folder when it is not there; True when this call made it."""
    existed = os.path.lexists(folder)
    try:
        folder.mkdir(parents=parents, exist_ok=True)
    except OSError as error:
        raise GridLockError(
            message(
                folder,
                f"the folder cannot be made ({error.strerror})",
                "Check the free space and who may write there, or choose another with --out",
            )
        ) from error
    return not existed


def _create(path: Path, content: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NO_FOLLOW
    descriptor = os.open(path, flags, _MODE)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(content)


def acquire(
    folder: Path,
    *,
    parents: bool,
    pid: int | None = None,
    pid_alive: PidAlive = pid_is_alive,
    host: HostName = this_host,
) -> GridLock:
    """Make the folder if needed and take its lock; GridBusy when a live run holds it,
    GridLockError when the lock cannot be used."""
    made = _make_folder(folder, parents)
    path = folder / GRID_LOCK
    own = os.getpid() if pid is None else pid
    content = json.dumps({"pid": own, "host": host()}).encode()
    live = _live_pid(folder, pid_alive, host)
    if live is not None:
        raise _busy(folder, live)
    try:
        if os.path.lexists(path):  # stale: its process is gone
            os.unlink(path)
        _create(path, content)
    except FileExistsError:  # another run took it between the check and now
        raise _busy(folder, None) from None
    except OSError as error:
        raise GridLockError(
            message(
                path,
                f"the lock cannot be created ({error.strerror})",
                "Check the free space and who may write the folder, or choose another with --out",
            )
        ) from error
    return GridLock(folder, made)


def release(lock: GridLock, *, pid: int | None = None, host: HostName = this_host) -> None:
    """Remove the lock if it is still the plain file this run made (never through a link); then
    the folder, if this run made it and nothing else is in it."""
    path = lock.folder / GRID_LOCK
    own = os.getpid() if pid is None else pid
    try:
        if _owner(path) == (own, host()):
            os.unlink(path)
    except (GridLockError, OSError):  # gone, replaced or not ours: nothing of ours to remove
        return
    if lock.made_folder:
        try:
            lock.folder.rmdir()
        except OSError:  # the folder holds files now: it stays
            return
