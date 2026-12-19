"""The temporary folder of an installation: `tmp` in the data folder, not the system's (M5r9h).

pip downloads, unpacks and builds the packages (torch, cudnn: hundreds of MB) in the temporary
folder of the system, which on many Linux systems is a tmpfs, that is RAM. The steps of an
installation are given a folder of their own in the data folder instead (TMPDIR on POSIX,
TEMP and TMP on Windows, the variables `tempfile` reads). It is made empty at the start, under
the lock of the installation, and removed at the end whatever happened; what a run killed
before its end left behind is removed by the next one. The folder carries a mark file: a `tmp`
without it was not made by the app (a data folder chosen by the user may hold one of the user's
own), so it is never deleted and the installation stops. Standard library only: the launcher
installs through here with the system Python.
"""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from anima_merger.bootstrap.runner import InstallError
from anima_merger.bootstrap.uninstall import remove_path
from anima_merger.core.messages import message

TEMP_VARIABLES: Final = ("TMPDIR", "TEMP", "TMP")
MARKER_NAME: Final = ".anima-merger-install-tmp"
_FOLDER_MODE: Final = 0o700

WarnFn = Callable[[str], None]  # one line, already safe to show


def temp_environment(folder: Path) -> dict[str, str]:
    """The temporary-folder variables, all pointing to `folder`."""
    return dict.fromkeys(TEMP_VARIABLES, str(folder))


@contextmanager
def install_temp_folder(folder: Path, warn: WarnFn) -> Iterator[dict[str, str]]:
    """An empty `folder` only the user can use, for the whole `with`: yields the variables to
    give to the steps. Raises InstallError before the steps when it cannot be made ready; when
    it cannot be removed at the end, the installation still counts and `warn` names it."""
    _make_empty(folder)
    try:
        yield temp_environment(folder)
    finally:
        _remove_at_end(folder, warn)


def _made_by_the_app(folder: Path) -> bool:
    """A link (or junction) loses only itself; a real folder counts only with the mark file."""
    if folder.is_symlink() or os.path.isjunction(folder):
        return True
    return folder.is_dir() and (folder / MARKER_NAME).is_file()


def _remove_leftover(folder: Path) -> None:
    if not _made_by_the_app(folder):
        raise InstallError(
            message(
                folder,
                "the app did not make this, and it is where the installation keeps its "
                "temporary files, so it is left untouched",
                "Move or rename it, or choose another data folder, then run the setup again",
            )
        )
    try:
        remove_path(folder)
    except OSError as exc:
        raise InstallError(
            message(
                folder,
                f"a temporary folder left by an earlier installation could not be removed "
                f"({exc.strerror or exc})",
                "Close what may use it, delete it by hand and run the setup again",
            )
        ) from exc


def _make_empty(folder: Path) -> None:
    if os.path.lexists(folder):
        _remove_leftover(folder)
    try:
        folder.mkdir(mode=_FOLDER_MODE)
        os.chmod(folder, _FOLDER_MODE)  # mkdir's mode is reduced by the umask
        (folder / MARKER_NAME).write_bytes(b"")
    except OSError as exc:
        _forget_unmarked(folder)
        raise InstallError(
            message(
                folder,
                f"the temporary folder of the installation could not be created "
                f"({exc.strerror or exc})",
                "Check that the data folder exists and can be written, then run the setup again",
            )
        ) from exc


def _forget_unmarked(folder: Path) -> None:
    """The folder just made, still empty, goes when its mark could not be written: left there it
    would look like the user's to the next installation. Not there, or not empty: nothing to do,
    the error that brought here is what the user is told."""
    try:
        folder.rmdir()
    except OSError:
        return


def _remove_at_end(folder: Path, warn: WarnFn) -> None:
    try:
        remove_path(folder)
    except OSError as exc:
        warn(
            message(
                folder,
                f"the temporary folder of the installation could not be removed "
                f"({exc.strerror or exc})",
                "It is not needed any more: delete it by hand",
            )
        )
