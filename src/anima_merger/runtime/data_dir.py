"""Where the app's data folder and its settings file live, on each operating system.

Standard library only, and no Qt: `launcher.py` runs with the system Python before the venv
exists, and it must find the data folder to find the venv.

Order of the choice (`chosen_data_dir`): the environment variable ANIMA_MERGER_DATA_DIR, then the
folder saved in the settings file, then the default of the system. The settings file is never
inside a data folder the user chose: it is what says where that folder is.
"""

import json
import os
import stat
import unicodedata
from collections.abc import Mapping
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.messages import message

APP_DIR_NAME = "anima-merger-studio"
DATA_DIR_ENV = "ANIMA_MERGER_DATA_DIR"
SETTINGS_FILE_NAME = "settings.json"
WINDOW_STATE_FILE_NAME = "window.ini"
MAX_SETTINGS_BYTES = 1_048_576
MAX_PATH_CHARS = 4096
_SAVED_FIELD = "data_dir"
_FIX_SETTINGS = "Fix the file by hand, or rename it to start again from the default settings"

WINDOWS = "win32"  # as in `sys.platform`
_MACOS = "darwin"


_CHOOSE_ANOTHER = (
    f"Choose another data folder in the settings file or with the variable {DATA_DIR_ENV}"
)


class DataDirError(AnimaMergerError):
    """The data folder cannot be used; the message says why and what to do."""


def _absolute_from(env: Mapping[str, str], name: str, fallback: Path) -> Path:
    """The folder in the variable `name` if it is an absolute path (a relative one is ignored,
    as the XDG specification asks), else `fallback`."""
    value = env.get(name, "").strip()
    return Path(value) if value and Path(value).is_absolute() else fallback


def default_data_dir(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """The data folder when the user chose none (`platform` as in `sys.platform`)."""
    if platform == WINDOWS:
        base = _absolute_from(env, "LOCALAPPDATA", home / "AppData" / "Local")
    elif platform == _MACOS:
        base = home / "Library" / "Application Support"
    else:
        base = _absolute_from(env, "XDG_DATA_HOME", home / ".local" / "share")
    return base / APP_DIR_NAME


def default_config_dir(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """The folder of the settings file (`platform` as in `sys.platform`)."""
    if platform == WINDOWS:
        base = _absolute_from(env, "APPDATA", home / "AppData" / "Roaming")
    elif platform == _MACOS:
        base = home / "Library" / "Application Support"
    else:
        base = _absolute_from(env, "XDG_CONFIG_HOME", home / ".config")
    return base / APP_DIR_NAME


def settings_file(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """The settings file: always in the default config folder, whatever data folder is chosen."""
    return default_config_dir(platform, env, home) / SETTINGS_FILE_NAME


def window_state_file(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """Where the window keeps its size, position and last page: beside the settings file, so
    XDG_CONFIG_HOME (and a test's temporary config folder) moves both."""
    return default_config_dir(platform, env, home) / WINDOW_STATE_FILE_NAME


def _full_path(value: str, what: str, otherwise: str) -> Path:
    """`value` as a normalized folder path; `what` names where it came from in the error."""
    if len(value) > MAX_PATH_CHARS:
        raise DataDirError(
            f"{what} is longer than {MAX_PATH_CHARS} characters. "
            f"Set it to the full path of a folder, or {otherwise}"
        )
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise DataDirError(
            f"{what} has control or invisible characters ({value!r}). "
            f"Set it to the full path of a folder, or {otherwise}"
        )
    if not Path(value).is_absolute():
        raise DataDirError(
            f"{what} is not a full path ({value!r}). Set it to the full path of a folder, for "
            f"example /big/disk/anima-merger-studio, or {otherwise}"
        )
    return Path(os.path.normpath(value))


def _from_variable(value: str) -> Path:
    return _full_path(
        value, f"The variable {DATA_DIR_ENV}", "unset it to use the default data folder"
    )


def read_settings_bytes(path: Path) -> bytes | None:
    """The first bytes of the settings file (one more than the limit, to tell a file that is
    too big), or None when there is no file. OSError when it cannot be read or is not a
    regular file; opened without blocking, so a pipe put in its place cannot hang the app."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as handle:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise IsADirectoryError("not a regular file")
        return handle.read(MAX_SETTINGS_BYTES + 1)


def saved_data_dir(path: Path) -> Path | None:
    """The data folder saved in the settings file `path`, or None when there is no file or it
    names none. Read without pydantic, for the launcher: only this field is looked at, and the
    app checks the whole file once it runs from its venv."""
    try:
        raw = read_settings_bytes(path)
    except OSError as exc:
        problem = f"the settings file could not be read ({type(exc).__name__})"
        raise DataDirError(message(path, problem, "Check that it is a file you may read")) from exc
    if raw is None:
        return None
    if len(raw) > MAX_SETTINGS_BYTES:
        raise DataDirError(message(path, "the settings file is too big to be read", _FIX_SETTINGS))
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        problem = f"the settings file is not valid JSON ({type(exc).__name__})"
        raise DataDirError(message(path, problem, _FIX_SETTINGS)) from exc
    value = data.get(_SAVED_FIELD) if isinstance(data, dict) else None
    if value is None:
        return None
    if not isinstance(value, str):
        problem = f"{_SAVED_FIELD} in the settings file must be text, the full path of a folder"
        raise DataDirError(message(path, problem, _FIX_SETTINGS))
    return _full_path(
        value, f"{_SAVED_FIELD} in the settings file {str(path)!r}", "remove it from the file"
    )


def chosen_data_dir(env: Mapping[str, str], saved: Path | None, default: Path) -> Path:
    """The data folder to use: the variable, else the saved one, else `default`."""
    value = env.get(DATA_DIR_ENV, "")
    if value:
        return _from_variable(value)
    return saved if saved is not None else default


def check_data_dir(data_dir: Path) -> Path:
    """`data_dir` if it is a folder or can be created, else DataDirError. Nothing is created."""
    if data_dir == Path(data_dir.anchor):
        raise DataDirError(
            message(data_dir, "the root of a disk cannot be the data folder", _CHOOSE_ANOTHER)
        )
    try:
        # The nearest part that is there decides: the rest can be created under it. A link that
        # points nowhere is there too (lexists), and nothing can be created under it.
        existing = next(
            (part for part in (data_dir, *data_dir.parents) if os.path.lexists(part)), None
        )
        if existing is None or existing.is_dir():
            return data_dir
    except OSError as exc:
        problem = f"the data folder could not be checked ({type(exc).__name__})"
        raise DataDirError(message(data_dir, problem, _CHOOSE_ANOTHER)) from exc
    problem = "the data folder cannot be here, because this is not a folder"
    raise DataDirError(message(existing, problem, _CHOOSE_ANOTHER))
