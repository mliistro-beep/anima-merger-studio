"""The data of a version that kept them in the folders of the system, brought into the app (M5r9c).

Earlier versions kept their data in the data folder of the system (`~/.local/share/...` on
Linux) and the settings in its config folder. Started from `launcher.py`, the app now keeps all
in `data` beside it: these are copied there once, on request. What is copied is what the user
made (Library, History, logs, downloaded models, settings); the Python environment and the
install markers are not, because they hold full paths of the old folder, and are installed again.

Paths into the old data folder written in the JSON files are rewritten to the new folder, so a
chosen cover, a model in `models` or a History output keep working. The settings are copied
last: their presence says the copy is complete, and a copy cut short is simply done again.

Standard library only: this runs in the launcher, with the system Python, before the venv exists.
"""

import json
import os
import shutil
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.data_dir import (
    APP_CONFIG_FOLDER,
    APP_DIR_NAME,
    SETTINGS_FILE_NAME,
    WINDOW_STATE_FILE_NAME,
    system_config_dir,
    system_data_dir,
)

# The names the app uses (a test checks them against their modules, which need pydantic).
DATA_ITEMS: Final = ("library.json", "history.jsonl", "library", "logs", "models", "generated")
CONFIG_ITEMS: Final = (
    "recent.json",
    "weight_presets.json",
    WINDOW_STATE_FILE_NAME,
    SETTINGS_FILE_NAME,
)
SKIPPED_MARKER: Final = "old-data-skipped"
COPIED_MARKER: Final = "old-data-copied"
# Made again by the installer, so neither copied nor worth naming before a removal.
REINSTALLED: Final = ("venv", "sd-scripts", "markers", "work", "cache", "setup.lock")
_LOCK_SUFFIX: Final = ".lock"
ROOM_MARGIN: Final = 64 * 2**20
MAX_JSON_BYTES: Final = 256 * 1024 * 1024
_JSON_LINES: Final = ".jsonl"
_SAVED_FIELD: Final = "data_dir"
_TOOL_CACHES_IN_CACHE: Final = ("pip", "huggingface", "torch")
_TOOL_CACHES_IN_HOME: Final = (".triton", ".nv")


class OldDataError(AnimaMergerError):
    """The old data cannot be copied or removed; the message says why and what to do."""


@dataclass(frozen=True, slots=True)
class OldData:
    """The old folders that exist (a link in place of one is never taken)."""

    data_dir: Path | None
    config_dir: Path | None

    @property
    def found(self) -> bool:
        return self.data_dir is not None or self.config_dir is not None

    @property
    def folders(self) -> tuple[Path, ...]:
        # One folder on macOS, where data and settings share Application Support.
        found = (folder for folder in (self.data_dir, self.config_dir) if folder is not None)
        return tuple(dict.fromkeys(found))

    def copied_items(self) -> tuple[tuple[Path, str], ...]:
        """(source, path in the new folder) of what is copied, the settings last."""
        items: list[tuple[Path, str]] = []
        if self.data_dir is not None:
            items += [(self.data_dir / name, name) for name in DATA_ITEMS]
        if self.config_dir is not None:
            items += [
                (self.config_dir / name, f"{APP_CONFIG_FOLDER}/{name}") for name in CONFIG_ITEMS
            ]
        return tuple((source, name) for source, name in items if os.path.lexists(source))

    @property
    def copy_size(self) -> int:
        return sum(folder_size(source) for source, _ in self.copied_items())

    @property
    def total_size(self) -> int:
        return sum(folder_size(folder) for folder in self.folders)

    def not_copied(self) -> tuple[Path, ...]:
        """What is in the old folders and is neither copied nor installed again: files the
        user put there, which a removal deletes too."""
        copied = {source for source, _ in self.copied_items()}
        left: list[Path] = []
        for folder in self.folders:
            for item in _items(folder):
                kept = item in copied or item.name in REINSTALLED
                if not kept and not item.name.endswith(_LOCK_SUFFIX):
                    left.append(item)
        return tuple(left)


def _items(folder: Path) -> list[Path]:
    """What `folder` holds, sorted; a folder that cannot be listed is an `OldDataError`."""
    try:
        return sorted(folder.iterdir())
    except OSError as exc:
        raise OldDataError(
            f"The folder {str(folder)!r} of the earlier version cannot be read "
            f"({exc.strerror or exc}): check its permissions, then start the app again."
        ) from exc


def _real_folder(path: Path) -> Path | None:
    return path if path.is_dir() and not path.is_symlink() else None


def find_old_data(platform: str, env: Mapping[str, str], home: Path) -> OldData:
    """The folders an earlier version used, where the system puts them."""
    return OldData(
        _real_folder(system_data_dir(platform, env, home)),
        _real_folder(system_config_dir(platform, env, home)),
    )


def question_due(old: OldData, new_root: Path) -> bool:
    """True when old data exist and the new data folder has neither settings nor the answer
    "start without them"."""
    config = new_root / APP_CONFIG_FOLDER
    names = (SETTINGS_FILE_NAME, SKIPPED_MARKER, COPIED_MARKER)
    return old.found and not any((config / name).exists() for name in names)


def was_copied(new_root: Path) -> bool:
    """True when a copy of the old data into `new_root` was completed."""
    return (new_root / APP_CONFIG_FOLDER / COPIED_MARKER).is_file()


def mark_skipped(new_root: Path) -> None:
    """Remember that the user chose to start without the old data."""
    config = new_root / APP_CONFIG_FOLDER
    config.mkdir(parents=True, exist_ok=True)
    text = "The data of the earlier version were not copied.\n"
    (config / SKIPPED_MARKER).write_text(text, encoding="utf-8")


def folder_size(path: Path) -> int:
    """Bytes in `path`, links not followed."""
    if not path.is_dir() or path.is_symlink():
        try:
            return path.lstat().st_size
        except OSError:  # gone or unreadable: counted as nothing, like the files below
            return 0
    total = 0
    for folder, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(folder) / name).lstat().st_size
            except OSError:
                continue
    return total


def _free_bytes(folder: Path) -> int:
    existing = next(part for part in (folder, *folder.parents) if part.exists())
    return shutil.disk_usage(existing).free


def copy_old_data(old: OldData, new_root: Path) -> None:
    """Copy the old data into `new_root`, over what a copy cut short left there."""
    needed = old.copy_size
    if _free_bytes(new_root) < needed + ROOM_MARGIN:
        raise OldDataError(
            f"There is not enough room in {str(new_root)!r} to copy the data of the earlier "
            f"version ({needed // 2**20} MB). Free some space and start the launcher again."
        )
    try:
        for source, name in old.copied_items():
            _copy_item(source, new_root / name, old.data_dir, new_root)
        _write_marker(new_root / APP_CONFIG_FOLDER / COPIED_MARKER, "The data were copied.\n")
    except OSError as exc:
        raise OldDataError(
            f"The data of the earlier version could not be copied ({exc}). Nothing was "
            "removed: fix the cause, then start again with python3 launcher.py --move-old-data."
        ) from exc


def _copy_item(source: Path, target: Path, old_root: Path | None, new_root: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_dir() and not source.is_symlink():
        shutil.copytree(source, target, symlinks=True, dirs_exist_ok=True)
        return
    # Through a partial file: a copy cut short never leaves a truncated file (the settings
    # above all), and a link already at the target is replaced, not written through.
    partial = target.with_name(target.name + ".partial")
    text = _rewritten(source, old_root, new_root)
    if text is None:
        shutil.copy2(source, partial, follow_symlinks=False)
    else:
        partial.write_text(text, encoding="utf-8", errors="surrogateescape")
    os.replace(partial, target)


def _write_marker(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def _rewritten(source: Path, old_root: Path | None, new_root: Path) -> str | None:
    """The text of a JSON file with its paths moved, or None to copy it as it is (also when
    it cannot be read as JSON, or written back: NaN, nesting too deep)."""
    if source.suffix not in (".json", _JSON_LINES) or source.is_symlink():
        return None
    if old_root is None or source.stat().st_size > MAX_JSON_BYTES:
        return None
    text = source.read_text(encoding="utf-8", errors="surrogateescape")
    try:
        return _rewritten_text(source, text, old_root, new_root)
    except (ValueError, RecursionError):
        return None


def _rewritten_text(source: Path, text: str, old_root: Path, new_root: Path) -> str | None:
    if source.suffix == _JSON_LINES:
        # Split on the line end only: a JSON string may hold other line separators (U+2028).
        lines = text.split("\n")
        moved_lines = [_moved_line(line, old_root, new_root) for line in lines]
        return None if moved_lines == lines else "\n".join(moved_lines)
    data = json.loads(text)
    moved = _moved(data, old_root, new_root)
    if source.name == SETTINGS_FILE_NAME:
        moved = _default_data_dir_unset(moved, new_root)
    if moved == data:
        return None
    return json.dumps(moved, indent=1, ensure_ascii=True, allow_nan=False) + "\n"


def _default_data_dir_unset(settings: object, new_root: Path) -> object:
    """The settings without a chosen data folder when it is the new default one."""
    if isinstance(settings, dict) and settings.get(_SAVED_FIELD) == str(new_root):
        return {**settings, _SAVED_FIELD: None}
    return settings


def _moved_line(line: str, old_root: Path, new_root: Path) -> str:
    if not line.strip():
        return line
    try:
        data = json.loads(line)
    except ValueError:
        return line
    moved = _moved(data, old_root, new_root)
    if moved == data:
        return line
    return json.dumps(moved, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def _old_forms(old_root: Path) -> tuple[str, ...]:
    """The old folder as written, and as it resolves (a home reached through a link)."""
    try:
        resolved = str(old_root.resolve())
    except (OSError, RuntimeError):
        resolved = str(old_root)
    return tuple(dict.fromkeys((str(old_root), resolved)))


def _moved(value: object, old_root: Path, new_root: Path) -> object:
    """`value` with every string that is a path in `old_root` moved into `new_root`."""
    if isinstance(value, str):
        for old in _old_forms(old_root):
            if value == old:
                return str(new_root)
            for separator in {os.sep, "/"}:
                if value.startswith(old + separator):
                    return str(new_root) + value[len(old) :]
        return value
    if isinstance(value, list):
        return [_moved(item, old_root, new_root) for item in value]
    if isinstance(value, dict):
        return {key: _moved(item, old_root, new_root) for key, item in value.items()}
    return value


def links_into(old: OldData, new_root: Path) -> tuple[Path, ...]:
    """Links among the copied data that point into the old folders: they break when those
    are removed."""
    found: list[Path] = []
    for _, name in old.copied_items():
        for path in _tree(new_root / name):
            if path.is_symlink() and any(_overlaps(path, folder) for folder in old.folders):
                found.append(path)
    return tuple(found)


def _tree(path: Path) -> list[Path]:
    if not path.is_dir() or path.is_symlink():
        return [path]
    paths = [path]
    for folder, folders, files in os.walk(path):
        paths += [Path(folder) / name for name in (*folders, *files)]
    return paths


def remove_old_data(old: OldData, protected: tuple[Path, ...]) -> None:
    """Delete the old folders; never one that is, holds or is inside a `protected` folder (the
    data folder in use, the folder of the app)."""
    for folder in old.folders:
        if any(_overlaps(folder, kept) for kept in protected):
            raise OldDataError(
                f"{str(folder)!r} is, holds or is inside the data folder in use or the folder of "
                "the app: nothing was removed."
            )
        if folder.name != APP_DIR_NAME or folder.is_symlink():
            raise OldDataError(f"{str(folder)!r} is not a folder of the app: nothing was removed.")
    for folder in old.folders:
        try:
            shutil.rmtree(folder)
        except OSError as exc:
            raise OldDataError(
                f"{str(folder)!r} could not be removed completely ({exc}). Delete it by hand."
            ) from exc


def _overlaps(first: Path, second: Path) -> bool:
    a, b = first.resolve(), second.resolve()
    return a == b or a in b.parents or b in a.parents


def tool_caches(env: Mapping[str, str], home: Path) -> tuple[Path, ...]:
    """Caches of the tools (pip, HuggingFace, torch, triton, CUDA) outside the app: earlier
    installs filled them, but other programs may use them too, so they are only named."""
    value = env.get("XDG_CACHE_HOME", "").strip()
    cache = Path(value) if value and Path(value).is_absolute() else home / ".cache"
    found = [cache / name for name in _TOOL_CACHES_IN_CACHE]
    found += [home / name for name in _TOOL_CACHES_IN_HOME]
    return tuple(folder for folder in found if _real_folder(folder) is not None)
