"""`python3 launcher.py --add-to-menu`: an entry for the app in the menu of the applications.

Linux only, as the freedesktop.org desktop entry the menus of GNOME, KDE, Xfce and the others
read: `anima-merger-studio.desktop` in `$XDG_DATA_HOME/applications` (`~/.local/share/...`).
It is the one file of the app outside its folder, because the menu reads it only there; the
entry names the folder of the app it starts (`APP_FOLDER_KEY`), so --uninstall removes it only
for its own copy, and a file of the same name the app did not write is never replaced (M5f1).

Standard library only: it runs with the system Python, from `bootstrap.launch`.
"""

import contextlib
import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

from anima_merger.core.errors import AnimaMergerError

ADD_TO_MENU: Final = "--add-to-menu"
ENTRY_NAME: Final = "anima-merger-studio.desktop"
APP_FOLDER_KEY: Final = "X-Anima-Merger-App-Folder"
ICON_FILE: Final = Path("src") / "anima_merger" / "ui" / "assets" / "app-icon.svg"
_LAUNCHER: Final = "launcher.py"
_ENTRY_MODE: Final = 0o644
_DELETE_CHARACTER: Final = 0x7F
_FIRST_PRINTABLE: Final = 0x20
# Characters that make an argument of Exec quoted, and those escaped inside the quotes
# (Desktop Entry Specification 1.5, "The Exec key").
_RESERVED: Final = frozenset(" \t\"'\\><~|&;$*?#()`")
_ESCAPED_IN_QUOTES: Final = frozenset('"`$\\')

WriteFn = Callable[[str], None]


class MenuEntryError(AnimaMergerError):
    """The entry could not be added: the message says why and what to do."""


def menu_entry_path(environment: Mapping[str, str], home: Path) -> Path:
    """Where the menu reads the entries of the user; a relative XDG_DATA_HOME is ignored."""
    chosen = environment.get("XDG_DATA_HOME", "")
    base = Path(chosen) if chosen and Path(chosen).is_absolute() else home / ".local" / "share"
    return base / "applications" / ENTRY_NAME


def _is_text(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeError:  # a file name in another encoding, kept as escaped bytes
        return False
    return True


def _checked(text: str) -> str:
    control = any(ord(c) < _FIRST_PRINTABLE or ord(c) == _DELETE_CHARACTER for c in text)
    if control or not _is_text(text):
        raise MenuEntryError(
            f"{text!r} holds a line end, another control character or bytes that are not "
            "UTF-8 text, which a menu entry cannot hold: move the app to a folder with a plain "
            "name, then try again."
        )
    return text


def _string(text: str) -> str:
    """A value of the entry: backslashes escaped (control characters are refused first)."""
    return _checked(text).replace("\\", "\\\\")


def _argument(text: str) -> str:
    """One argument of Exec: quoted when needed, then escaped as a value, % doubled."""
    if any(c in _RESERVED for c in _checked(text)):
        inner = "".join(f"\\{c}" if c in _ESCAPED_IN_QUOTES else c for c in text)
        text = f'"{inner}"'
    return text.replace("\\", "\\\\").replace("%", "%%")


def entry_text(app_folder: Path, python: str) -> str:
    """The desktop entry that starts the launcher of `app_folder` with `python`."""
    exec_line = f"{_argument(python)} {_argument(str(app_folder / _LAUNCHER))}"
    lines = (
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.5",
        "Name=Anima Merger Studio",
        "GenericName=Model merger",
        "Comment=Merge, bake, extract and analyze Anima checkpoints and LoRAs",
        f"Exec={exec_line}",
        f"TryExec={_string(python)}",
        f"Path={_string(str(app_folder))}",
        f"Icon={_string(str(app_folder / ICON_FILE))}",
        "Terminal=false",
        "Categories=Graphics;",
        f"{APP_FOLDER_KEY}={_string(str(app_folder))}",
    )
    return "\n".join(lines) + "\n"


def _unescaped(value: str) -> str:
    out: list[str] = []
    characters = iter(value)
    for character in characters:
        out.append(next(characters, "") if character == "\\" else character)
    return "".join(out)


def _owner(entry: Path) -> Path | None:
    """The folder of the app an entry starts, or None when the app did not write it."""
    try:
        lines = entry.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return None
    prefix = f"{APP_FOLDER_KEY}="
    for line in lines:
        if line.startswith(prefix):
            return Path(_unescaped(line.removeprefix(prefix)))
    return None


def our_entry(app_folder: Path, environment: Mapping[str, str], home: Path) -> Path | None:
    """The entry in the menu when it starts this copy of the app (for --uninstall)."""
    entry = menu_entry_path(environment, home)
    return entry if entry.is_file() and _owner(entry) == app_folder else None


def _write(entry: Path, text: str) -> None:
    """Through a new `.partial` file, never through a link or a file left at that name."""
    partial = entry.with_name(entry.name + ".partial")
    try:
        entry.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(partial):  # a leftover of ours, or a link: only the name goes
            partial.unlink()
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        with os.fdopen(os.open(partial, flags, _ENTRY_MODE), "w", encoding="utf-8") as file:
            file.write(text)
        partial.chmod(_ENTRY_MODE)  # whatever the umask
        os.replace(partial, entry)
    except OSError as exc:
        with contextlib.suppress(OSError):
            partial.unlink(missing_ok=True)
        raise MenuEntryError(
            f"The menu entry {str(entry)!r} could not be written ({exc}). Check that you can "
            "write in that folder, then try again."
        ) from exc


def _previous_owner(entry: Path) -> Path | None:
    """Who wrote the entry already there; an error when it is not ours."""
    if not os.path.lexists(entry):
        return None
    owner = _owner(entry)
    if owner is None:
        raise MenuEntryError(
            f"{str(entry)!r} exists and was not written by Anima Merger Studio: it was left "
            "untouched. Rename or delete it if it is an old entry of yours, then try again."
        )
    return owner


def add_to_menu(  # noqa: PLR0913 - the outside world is passed in, so the tests can replace it
    app_folder: Path,
    environment: Mapping[str, str],
    home: Path,
    platform: str,
    python: str,
    out: WriteFn,
    err: WriteFn,
) -> Path:
    """--add-to-menu: write the entry (or replace our own), then say where it is."""
    if not platform.startswith("linux"):
        raise MenuEntryError(
            f"{ADD_TO_MENU} works only on Linux for now: start the app with "
            f"python3 {_LAUNCHER} from its folder."
        )
    icon = app_folder / ICON_FILE
    if not icon.is_file():
        raise MenuEntryError(
            f"The icon of the app {str(icon)!r} is missing, so the folder of the app is not "
            "complete: download the app again, then add it to the menu."
        )
    text = entry_text(app_folder, python)
    entry = menu_entry_path(environment, home)
    if sys.prefix != sys.base_prefix:
        err(
            f"Warning: {python!r} is the Python of a virtual environment: the menu entry stops "
            "working if that environment is deleted. Run the launcher with the python3 of the "
            "system to avoid it."
        )
    previous = _previous_owner(entry)
    _write(entry, text)
    if previous is not None and previous != app_folder:
        out(
            f"The menu entry started the copy of the app in {str(previous)!r}: now it starts "
            "this one."
        )
    out(f"Added Anima Merger Studio to the menu of the applications: {entry}")
    out(
        f"python3 {_LAUNCHER} --uninstall removes it with the rest of the app; to remove only "
        "the entry, delete that file."
    )
    return entry
