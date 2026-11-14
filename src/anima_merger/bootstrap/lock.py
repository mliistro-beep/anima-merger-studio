"""One installation at a time in a data folder. Standard library only.

Two setups running together (two terminals, a double click) would write the same venv and the
same markers. The lock is a file in the data folder held for the whole run; the system releases
it when the process ends, however it ends, so a crashed setup never blocks the next one.
"""

import contextlib
import os
from collections.abc import Iterator

from anima_merger.bootstrap.runner import InstallError
from anima_merger.core.messages import message
from anima_merger.runtime.paths import RuntimePaths

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl: the lock is not taken there
    fcntl = None  # type: ignore[assignment]

LOCK_NAME = "setup.lock"
_PRIVATE_MODE = 0o600


class SetupAlreadyRunning(InstallError):
    """Another setup holds the lock of this data folder."""


@contextlib.contextmanager
def install_lock(paths: RuntimePaths) -> Iterator[None]:
    """Hold the lock of the data folder (which must exist) while the block runs."""
    path = paths.root / LOCK_NAME
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, _PRIVATE_MODE)
    except OSError as exc:
        problem = f"the lock file of the setup could not be opened ({type(exc).__name__})"
        advice = "Check that the data folder is writable and that this name is not a link"
        raise InstallError(message(path, problem, advice)) from exc
    try:
        if fcntl is not None:  # pragma: no branch - None only on Windows
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise SetupAlreadyRunning(
                    message(
                        paths.root,
                        "another setup is running in this data folder",
                        "Wait for it to finish, then run the setup again if something is missing",
                    )
                ) from exc
        yield
    finally:
        os.close(descriptor)
