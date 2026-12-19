"""Where the generated images go, and the places where they would be hidden or deleted.

Standard library and no Qt (the settings apart). The folder chosen in the settings wins; else a
folder of the app among the pictures of the user, easy to find in the file manager (decision of
the user, 2026-12-03); else, when the system has no folder of pictures, or when the variable
ANIMA_MERGER_DATA_DIR is set (an isolated run), `generated` in the data folder.
Nothing is created here.
"""

import errno
import os
import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path

from anima_merger.runtime.data_dir import APP_HOME_ENV, DATA_DIR_ENV, WINDOWS, read_settings_bytes
from anima_merger.runtime.paths import IMAGES_FOLDER_NAME, RuntimePaths
from anima_merger.runtime.settings import Settings

__all__ = [
    "IMAGES_FOLDER_NAME",
    "RiskyPlace",
    "images_folder",
    "pictures_dir",
    "risky_place",
    "unusable_reason",
]

_MACOS = "darwin"
_USER_DIRS_FILE = "user-dirs.dirs"  # of xdg-user-dirs: the names in the language of the desktop
# `KEY="value"` of a shell file: a character after a backslash is taken as it is
_PICTURES_LINE = re.compile(r'\s*XDG_PICTURES_DIR="((?:\\.|[^"\\])*)"')
_ESCAPED = re.compile(r"\\(.)")
_HOME_PREFIX = "$HOME"
_MAYBE_NOT_THERE = (errno.ENOENT, errno.ENOTDIR, errno.EACCES)  # its parent decides
_CACHE_NAME = ".cache"
_UNIX_TEMPORARY = ("/tmp", "/var/tmp", "/dev/shm", "/run/user")  # noqa: S108  # nosec B108 - only compared
_TEMPORARY_VARIABLES = ("TMPDIR", "TEMP", "TMP", "XDG_RUNTIME_DIR")


class RiskyPlace(StrEnum):
    """A place where images are easily forgotten (a cache) or deleted (temporary files)."""

    CACHE = "cache"
    TEMPORARY = "temporary"


def _absolute(env: Mapping[str, str], name: str) -> Path | None:
    value = env.get(name, "").strip()
    return Path(value) if value and Path(value).is_absolute() else None


def _desktop_pictures(env: Mapping[str, str], home: Path) -> Path | None:
    """The folder of pictures the Linux desktop names (the last one, as in a shell), or None."""
    config = _absolute(env, "XDG_CONFIG_HOME") or home / ".config"
    try:
        raw = read_settings_bytes(config / _USER_DIRS_FILE)  # bounded, never blocks on a pipe
    except OSError:
        return None
    found: Path | None = None
    for line in (raw or b"").decode("utf-8", "replace").splitlines():
        match = _PICTURES_LINE.match(line)
        if match is None:
            continue
        written = match[1]
        in_home = written == _HOME_PREFIX or written.startswith(f"{_HOME_PREFIX}/")
        value = _ESCAPED.sub(r"\1", written.removeprefix(_HOME_PREFIX) if in_home else written)
        if in_home:
            found = Path(os.path.normpath(f"{home}/{value}"))
        elif Path(value).is_absolute():
            found = Path(os.path.normpath(value))
    return found


def pictures_dir(platform: str, env: Mapping[str, str], home: Path) -> Path | None:
    """The folder of pictures of the user when it is there (`platform` as in `sys.platform`).
    A desktop that names the home folder itself has none. A data folder given by the variable is
    an isolated run: it keeps its images inside, so it has none either; nor has the app started
    by the launcher, which keeps all it writes in its own folder (r9a)."""
    if env.get(DATA_DIR_ENV) or env.get(APP_HOME_ENV):
        return None
    folder = home / "Pictures"
    if platform not in (WINDOWS, _MACOS):
        folder = _desktop_pictures(env, home) or folder
    return folder if folder != home and os.path.isdir(folder) else None


def images_folder(settings: Settings, paths: RuntimePaths) -> Path:
    """The folder of the images: the chosen one, else the default."""
    return settings.images_dir if settings.images_dir is not None else paths.default_images_dir


def unusable_reason(folder: Path) -> int | None:
    """Why images cannot be saved in `folder` (an `errno` value), or None when they can: it, or
    when it is not there its nearest parent, is a folder that may be written. An early check, as
    `check_folder_writable`: the real write has the final word. Nothing is made."""
    for part in (folder, *folder.parents):
        try:
            os.lstat(part)
        except ValueError:  # a character no path can hold
            return errno.EINVAL
        except OSError as problem:
            if problem.errno not in _MAYBE_NOT_THERE:
                return problem.errno  # a name too long, for example
            continue
        if not os.path.isdir(part):
            return errno.ENOTDIR
        return None if os.access(part, os.W_OK | os.X_OK) else errno.EACCES
    return errno.ENOENT


def _caches(platform: str, env: Mapping[str, str], home: Path) -> list[Path | None]:
    found = [_absolute(env, "XDG_CACHE_HOME"), home / _CACHE_NAME]
    if platform == _MACOS:
        found.append(home / "Library" / "Caches")
    return found


def _temporary(platform: str, env: Mapping[str, str]) -> list[Path | None]:
    found = [_absolute(env, name) for name in _TEMPORARY_VARIABLES]
    if platform != WINDOWS:
        found += [Path(name) for name in _UNIX_TEMPORARY]
    return found


def risky_place(
    folder: Path,
    platform: str,
    env: Mapping[str, str],
    home: Path,
    *,
    follow_links: bool = True,
) -> RiskyPlace | None:
    """Whether `folder`, or what it links to, is in a cache folder or among temporary files.
    Without `follow_links` only the names count and the disk is not read (it may be slow)."""

    def forms_of(path: Path) -> set[Path]:
        plain = Path(os.path.abspath(path))
        return {plain, Path(os.path.realpath(path))} if follow_links else {plain}

    forms = forms_of(folder)

    def inside(places: list[Path | None]) -> bool:
        known = [form for place in places if place for form in forms_of(place)]
        return any(form.is_relative_to(place) for form in forms for place in known)

    if any(_CACHE_NAME in form.parts for form in forms) or inside(_caches(platform, env, home)):
        return RiskyPlace.CACHE
    return RiskyPlace.TEMPORARY if inside(_temporary(platform, env)) else None
