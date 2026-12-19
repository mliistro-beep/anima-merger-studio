"""Where the app's data folder and its settings file live, on each operating system.

Standard library only, and no Qt: `launcher.py` runs with the system Python before the venv
exists, and it must find the data folder to find the venv.

Order of the choice (`chosen_data_dir`): the environment variable ANIMA_MERGER_DATA_DIR, then the
folder saved in the settings file, then the default. The settings file is never inside a data
folder the user chose: it is what says where that folder is.

The default (r9a): `launcher.py` sets ANIMA_MERGER_HOME to its own folder, and then everything the
app writes is in `data` there, the settings in `data/config`: deleting the folder of the app
removes it all. Without the variable (the app run from a development venv) the default is the
folder of the system (XDG on Linux).
"""

import json
import os
import stat
import unicodedata
from collections.abc import Mapping
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.messages import message_t
from anima_merger.i18n import N_, t

APP_DIR_NAME = "anima-merger-studio"
DATA_DIR_ENV = "ANIMA_MERGER_DATA_DIR"
APP_HOME_ENV = "ANIMA_MERGER_HOME"
APP_DATA_FOLDER = "data"
APP_CONFIG_FOLDER = "config"
SETTINGS_FILE_NAME = "settings.json"
WINDOW_STATE_FILE_NAME = "window.ini"
MAX_SETTINGS_BYTES = 1_048_576
MAX_PATH_CHARS = 4096
_SAVED_FIELD = "data_dir"
_FIX_SETTINGS = N_("Fix the file by hand, or rename it to start again from the default settings")

WINDOWS = "win32"  # as in `sys.platform`
_MACOS = "darwin"


_CHOOSE_ANOTHER = N_(
    "Choose another data folder in the settings file or with the variable {variable}"
)


class DataDirError(AnimaMergerError):
    """The data folder cannot be used; the message says why and what to do."""


def _absolute_from(env: Mapping[str, str], name: str, fallback: Path) -> Path:
    """The folder in the variable `name` if it is an absolute path (a relative one is ignored,
    as the XDG specification asks), else `fallback`."""
    value = env.get(name, "").strip()
    return Path(value) if value and Path(value).is_absolute() else fallback


def app_home(env: Mapping[str, str]) -> Path | None:
    """The folder of the app that `launcher.py` gives in ANIMA_MERGER_HOME, normalized, or None
    without the variable; DataDirError when it is not a usable full path."""
    value = env.get(APP_HOME_ENV, "")
    if not value:
        return None
    if len(value) > MAX_PATH_CHARS or not Path(value).is_absolute():
        raise DataDirError(_app_home_problem(value))
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise DataDirError(_app_home_problem(value))
    return Path(os.path.normpath(value))


def _app_home_problem(value: str) -> str:
    return t(
        "The variable {variable} is not the full path of a folder ({value}). Start the app with "
        "launcher.py, which sets it, or unset it",
        variable=APP_HOME_ENV,
        value=repr(value[:200]),
    )


def default_data_dir(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """The data folder when the user chose none (`platform` as in `sys.platform`): `data` in
    the folder of the app when the launcher gives it, else the folder of the system."""
    folder = app_home(env)
    if folder is not None:
        return folder / APP_DATA_FOLDER
    return system_data_dir(platform, env, home)


def system_data_dir(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """The data folder the system would give the app, whatever ANIMA_MERGER_HOME says: where
    older versions kept their data, beside the folders of other apps."""
    if platform == WINDOWS:
        base = _absolute_from(env, "LOCALAPPDATA", home / "AppData" / "Local")
    elif platform == _MACOS:
        base = home / "Library" / "Application Support"
    else:
        base = _absolute_from(env, "XDG_DATA_HOME", home / ".local" / "share")
    return base / APP_DIR_NAME


def default_config_dir(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """The folder of the settings file (`platform` as in `sys.platform`): `data/config` in the
    folder of the app when the launcher gives it, else the folder of the system."""
    folder = app_home(env)
    if folder is not None:
        return folder / APP_DATA_FOLDER / APP_CONFIG_FOLDER
    return system_config_dir(platform, env, home)


def system_config_dir(platform: str, env: Mapping[str, str], home: Path) -> Path:
    """The folder of the settings file the system would give, whatever ANIMA_MERGER_HOME says."""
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


def _too_long_error(settings_path: Path | None) -> DataDirError:
    if settings_path is None:
        return DataDirError(
            t(
                "The variable {variable} is longer than {limit} characters. Set it to the full "
                "path of a folder, or unset it to use the default data folder",
                variable=DATA_DIR_ENV,
                limit=MAX_PATH_CHARS,
            )
        )
    return DataDirError(
        t(
            "data_dir in the settings file {path} is longer than {limit} characters. Set it to "
            "the full path of a folder, or remove it from the file",
            path=repr(str(settings_path)),
            limit=MAX_PATH_CHARS,
        )
    )


def _hidden_characters_error(value: str, settings_path: Path | None) -> DataDirError:
    if settings_path is None:
        return DataDirError(
            t(
                "The variable {variable} has control or invisible characters ({value}). Set it "
                "to the full path of a folder, or unset it to use the default data folder",
                variable=DATA_DIR_ENV,
                value=repr(value),
            )
        )
    return DataDirError(
        t(
            "data_dir in the settings file {path} has control or invisible characters "
            "({value}). Set it to the full path of a folder, or remove it from the file",
            path=repr(str(settings_path)),
            value=repr(value),
        )
    )


def _relative_error(value: str, settings_path: Path | None) -> DataDirError:
    if settings_path is None:
        return DataDirError(
            t(
                "The variable {variable} is not a full path ({value}). Set it to the full path "
                "of a folder, for example /big/disk/anima-merger-studio, or unset it to use the "
                "default data folder",
                variable=DATA_DIR_ENV,
                value=repr(value),
            )
        )
    return DataDirError(
        t(
            "data_dir in the settings file {path} is not a full path ({value}). Set it to the "
            "full path of a folder, for example /big/disk/anima-merger-studio, or remove it "
            "from the file",
            path=repr(str(settings_path)),
            value=repr(value),
        )
    )


def _full_path(value: str, settings_path: Path | None) -> Path:
    """`value` as a normalized folder path; `settings_path` is the settings file it was read
    from, or None for the variable (the error names where it came from)."""
    if len(value) > MAX_PATH_CHARS:
        raise _too_long_error(settings_path)
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise _hidden_characters_error(value, settings_path)
    if not Path(value).is_absolute():
        raise _relative_error(value, settings_path)
    return Path(os.path.normpath(value))


def _from_variable(value: str) -> Path:
    return _full_path(value, None)


def read_settings_bytes(path: Path) -> bytes | None:
    """The first bytes of the settings file (one more than the limit, to tell a file that is
    too big), or None when there is no file (see `read_limited_bytes`)."""
    return read_limited_bytes(path, MAX_SETTINGS_BYTES)


def read_limited_bytes(path: Path, limit: int) -> bytes | None:
    """At most `limit + 1` bytes of the file (one more, to tell a file that is too big), or None
    when there is no file. OSError when it cannot be read or is not a regular file; opened
    without blocking, so a pipe put in its place cannot hang the app."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    except FileNotFoundError:
        return None
    with os.fdopen(descriptor, "rb") as handle:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise IsADirectoryError("not a regular file")
        return handle.read(limit + 1)


def saved_data_dir(path: Path) -> Path | None:
    """The data folder saved in the settings file `path`, or None when there is no file or it
    names none. Read without pydantic, for the launcher: only this field is looked at, and the
    app checks the whole file once it runs from its venv."""
    try:
        raw = read_settings_bytes(path)
    except OSError as exc:
        problem = N_("the settings file could not be read ({reason})")
        advice = N_("Check that it is a file you may read")
        raise DataDirError(message_t(path, problem, advice, reason=type(exc).__name__)) from exc
    if raw is None:
        return None
    if len(raw) > MAX_SETTINGS_BYTES:
        raise DataDirError(
            message_t(path, N_("the settings file is too big to be read"), _FIX_SETTINGS)
        )
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError) as exc:
        problem = N_("the settings file is not valid JSON ({reason})")
        raise DataDirError(
            message_t(path, problem, _FIX_SETTINGS, reason=type(exc).__name__)
        ) from exc
    value = data.get(_SAVED_FIELD) if isinstance(data, dict) else None
    if value is None:
        return None
    if not isinstance(value, str):
        problem = N_("data_dir in the settings file must be text, the full path of a folder")
        raise DataDirError(message_t(path, problem, _FIX_SETTINGS))
    return _full_path(value, path)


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
            message_t(
                data_dir,
                N_("the root of a disk cannot be the data folder"),
                _CHOOSE_ANOTHER,
                variable=DATA_DIR_ENV,
            )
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
        problem = N_("the data folder could not be checked ({reason})")
        raise DataDirError(
            message_t(
                data_dir, problem, _CHOOSE_ANOTHER, reason=type(exc).__name__, variable=DATA_DIR_ENV
            )
        ) from exc
    problem = N_("the data folder cannot be here, because this is not a folder")
    raise DataDirError(message_t(existing, problem, _CHOOSE_ANOTHER, variable=DATA_DIR_ENV))


def check_app_home_writable(folder: Path) -> None:
    """Nothing when the app may write its `data` folder in `folder` (or create it), else
    DataDirError saying what to do: the app keeps all it writes there, never elsewhere."""
    target = folder / APP_DATA_FOLDER
    existing = next((part for part in (target, *target.parents) if os.path.lexists(part)), None)
    if existing is not None and existing.is_dir() and os.access(existing, os.W_OK | os.X_OK):
        return
    raise DataDirError(
        message_t(
            folder,
            N_(
                "the app cannot write in its own folder, where it keeps all its data (settings, "
                "Library, images, the Python environment)"
            ),
            N_(
                "Copy the app, without its data folder, into a folder of yours, for example in "
                "your home folder, and start it from there with launcher.py"
            ),
        )
    )
