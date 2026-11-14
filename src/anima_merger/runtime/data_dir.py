"""Where the app's data folder and its settings file live, on each operating system.

Standard library only, and no Qt: `launcher.py` runs with the system Python before the venv
exists, and it must find the data folder to find the venv.

Order of the choice (`chosen_data_dir`): the environment variable ANIMA_MERGER_DATA_DIR, then the
folder saved in the settings file, then the default of the system. The settings file is never
inside a data folder the user chose: it is what says where that folder is.
"""

import os
import unicodedata
from collections.abc import Mapping
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.core.messages import message

APP_DIR_NAME = "anima-merger-studio"
DATA_DIR_ENV = "ANIMA_MERGER_DATA_DIR"
SETTINGS_FILE_NAME = "settings.json"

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


def _from_variable(value: str) -> Path:
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in value):
        raise DataDirError(
            f"The variable {DATA_DIR_ENV} has control or invisible characters ({value!r}). "
            "Set it to the full path of a folder, or unset it to use the default data folder"
        )
    if not Path(value).is_absolute():
        raise DataDirError(
            f"The variable {DATA_DIR_ENV} is not a full path ({value!r}). Set it to the full "
            "path of a folder, for example /big/disk/anima-merger-studio, or unset it to use "
            "the default data folder"
        )
    return Path(os.path.normpath(value))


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
