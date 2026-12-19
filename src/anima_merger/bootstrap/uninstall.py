"""`python3 launcher.py --uninstall`: remove the app and all it wrote, keep the user's work.

Part of M5r9d.

What goes, after the word "delete" is typed in a terminal:

- the `data` folder of the app (venv, caches, downloaded models, generated images, Library,
  History, settings);
- the files of the app itself (`APP_ITEMS`), then its folder when nothing else is left in it;
  when that folder is a git checkout only `data` goes, so the code and its history stay;
- the folders an earlier version left in the folders of the system.
- the entry of the app in the menu of the applications, when it starts this copy
  (`bootstrap.menu_entry`, M5f1).

What stays and is only named: anything else found in the folder of the app, the folders the
settings point at outside `data` (LoRA folders of the Library, images, outputs, a data folder
chosen elsewhere), which hold the user's work, and the caches of the tools in the home folder,
which other programs may use too. When one of those folders is, or is inside, something that
would be deleted, nothing is deleted and the message says what to move.

Texts in English: the launcher runs before the venv, and the translations need pydantic.
Standard library only.
"""

import json
import os
import shutil
import stat
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.bootstrap.menu_entry import our_entry
from anima_merger.bootstrap.old_data import (
    OldData,
    OldDataError,
    find_old_data,
    folder_size,
    remove_old_data,
    tool_caches,
)
from anima_merger.bootstrap.old_data_prompt import Console, size_text
from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.data_dir import (
    APP_CONFIG_FOLDER,
    APP_DATA_FOLDER,
    MAX_SETTINGS_BYTES,
    SETTINGS_FILE_NAME,
    DataDirError,
    chosen_data_dir,
    read_limited_bytes,
    saved_data_dir,
)

UNINSTALL: Final = "--uninstall"
_DELETE_WORD: Final = "delete"
_LAUNCHER: Final = "launcher.py"
_PACKAGE: Final = Path("src") / "anima_merger" / "bootstrap"
_GIT: Final = ".git"
# What the folder of the app holds besides `data`: its own files, and what Python and the
# development tools leave beside them. Anything else is the user's and stays.
APP_ITEMS: Final = frozenset(
    {
        _LAUNCHER,
        "src",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "THIRD_PARTY_NOTICES.md",
        "PLAN.md",
        "CLAUDE.md",
        "DOCS",
        "tests",
        ".gitignore",
        ".claude",
        "build",
        ".venv",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".coverage",
        "__pycache__",
    }
)
# The folders of the settings (runtime.settings.Settings) the user may have filled with work.
FOLDER_FIELDS: Final = ("images_dir", "checkpoint_output_dir", "lora_output_dir")
FOLDER_LISTS: Final = ("library_dirs",)


class UninstallError(AnimaMergerError):
    """The app could not be removed, or not completely: the message names what is left."""


@dataclass(frozen=True, slots=True)
class UninstallPlan:
    """What --uninstall deletes (`data`, `app_items`, the old folders) and what it only names:
    `kept` (folders of the user's outside `data`), `foreign` (other things in the folder of
    the app) and `caches` (of the tools, shared with other programs)."""

    app_folder: Path
    git_checkout: bool
    old: OldData
    app_items: tuple[Path, ...]
    foreign: tuple[Path, ...]
    kept: tuple[Path, ...]
    caches: tuple[Path, ...]
    menu_entry: Path | None = None  # in the menu of the applications, for this copy only

    @property
    def data_folder(self) -> Path:
        return self.app_folder / APP_DATA_FOLDER

    @property
    def deleted(self) -> tuple[Path, ...]:
        return (*self.old.folders, self.data_folder, *self.app_items)


def _resolved(path: Path) -> Path:
    try:
        return path.resolve()
    except (OSError, RuntimeError):
        return path.absolute()


def _inside(path: Path, folder: Path) -> bool:
    """`path` is `folder` or inside it."""
    child, parent = _resolved(path), _resolved(folder)
    return child == parent or parent in child.parents


def _paths(values: list[object]) -> list[Path]:
    found: list[Path] = []
    for value in values:
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            continue
        path = Path(value)
        if path.is_absolute():  # the settings keep full paths: anything else is not theirs
            found.append(path)
    return found


def external_folders(settings_path: Path, data_folder: Path) -> tuple[Path, ...]:
    """The folders the settings file names outside `data_folder`, read without pydantic.

    A file that is missing, too big or not the expected JSON names none: the uninstaller must
    work even when the settings are damaged, and these folders are only named."""
    try:
        raw = read_limited_bytes(settings_path, MAX_SETTINGS_BYTES)
        data = json.loads(raw.decode("utf-8")) if raw is not None else None
    except (OSError, ValueError, RecursionError):
        return ()
    if not isinstance(data, dict):
        return ()
    values: list[object] = []
    for name in FOLDER_LISTS:
        listed = data.get(name)
        if isinstance(listed, list):
            values += listed
    values += [data.get(name) for name in FOLDER_FIELDS]
    found = [path for path in _paths(values) if not _inside(path, data_folder)]
    return tuple(dict.fromkeys(found))


def _chosen_elsewhere(data_folder: Path, environment: Mapping[str, str]) -> tuple[Path, ...]:
    """A data folder chosen outside the app. The settings file read is the one in `data`: the
    launcher always tells the app its folder, so the settings live there (r9a)."""
    settings = data_folder / APP_CONFIG_FOLDER / SETTINGS_FILE_NAME
    try:
        saved = saved_data_dir(settings)
    except DataDirError:
        saved = None
    try:
        chosen = chosen_data_dir(environment, saved, data_folder)
    except DataDirError:
        return ()
    return () if _inside(chosen, data_folder) else (chosen,)


def _check_app_folder(app_folder: Path, home: Path) -> None:
    """Only a folder of the app goes: never the home folder, one that holds it, or a folder
    that merely holds a copy of the launcher."""
    if _resolved(app_folder) in (_resolved(home), *_resolved(home).parents):
        raise UninstallError(
            f"{str(app_folder)!r} is the home folder or holds it, not a folder of the app: "
            "nothing was deleted."
        )
    if not (app_folder / _LAUNCHER).is_file() or not (app_folder / _PACKAGE).is_dir():
        raise UninstallError(
            f"{str(app_folder)!r} has no {_LAUNCHER} and {_PACKAGE.as_posix()}, so it is not a "
            "folder of the app: nothing was deleted."
        )


def _contents(app_folder: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """The items of the app beside `data`, and the other things in its folder."""
    try:
        items = sorted(app_folder.iterdir())
    except OSError as exc:
        raise UninstallError(
            f"The folder of the app {str(app_folder)!r} could not be read ({exc}): nothing was "
            "deleted."
        ) from exc
    others = [item for item in items if item.name != APP_DATA_FOLDER]
    own = tuple(item for item in others if item.name in APP_ITEMS)
    return own, tuple(item for item in others if item.name not in APP_ITEMS)


def _check_kept(kept: tuple[Path, ...], deleted: tuple[Path, ...]) -> None:
    for folder in kept:
        for going in deleted:
            if _inside(folder, going):
                raise UninstallError(
                    f"{str(folder)!r} holds your own work, and it is, or is inside, "
                    f"{str(going)!r}, which uninstalling deletes: nothing was deleted. Move it "
                    "elsewhere first, or delete by hand what you no longer need."
                )


def plan_uninstall(
    app_folder: Path, environment: Mapping[str, str], home: Path, platform: str
) -> UninstallPlan:
    """What --uninstall removes and what it only names; an error when one of the user's
    folders would go with it."""
    _check_app_folder(app_folder, home)
    data = app_folder / APP_DATA_FOLDER
    settings = data / APP_CONFIG_FOLDER / SETTINGS_FILE_NAME
    named = _chosen_elsewhere(data, environment) + external_folders(settings, data)
    kept = tuple(dict.fromkeys(named))
    git_checkout = (app_folder / _GIT).exists()
    app_items, foreign = ((), ()) if git_checkout else _contents(app_folder)
    plan = UninstallPlan(
        app_folder=app_folder,
        git_checkout=git_checkout,
        old=find_old_data(platform, environment, home),
        app_items=app_items,
        foreign=foreign,
        kept=kept,
        caches=tool_caches(environment, home),
        menu_entry=our_entry(app_folder, environment, home),
    )
    _check_kept(plan.kept, plan.deleted)
    return plan


def _size_of(path: Path) -> str:
    try:
        return size_text(folder_size(path))
    except OSError:
        return "size unknown"


def _list_plan(plan: UninstallPlan, console: Console) -> None:
    data = plan.data_folder
    console.out(f"This deletes the data of the app in {str(data)!r}:")
    if data.is_symlink():
        console.out("  (a link to another folder: only the link goes, not what it points at)")
    elif data.is_dir():
        try:
            for item in sorted(data.iterdir()):
                console.out(f"  {item.name}  ({_size_of(item)})")
        except OSError as exc:
            console.out(f"  (its contents could not be listed: {exc})")
    console.out(
        "Your generated images, the Library, the History and the downloaded models in it go "
        "too: copy first what you want to keep."
    )
    if plan.git_checkout:
        console.out(
            f"{str(plan.app_folder)!r} is a git checkout: its code and history stay, only "
            f"{APP_DATA_FOLDER!r} goes."
        )
    else:
        console.out(f"Then the files of the app in {str(plan.app_folder)!r}:")
        for item in plan.app_items:
            console.out(f"  {item.name}")
    if plan.menu_entry is not None:
        console.out(f"And the entry of the app in the menu of the applications: {plan.menu_entry}")
    if plan.old.found:
        console.out("It also deletes what an earlier version left in the folders of the system:")
        for folder in plan.old.folders:
            console.out(f"  {folder}  ({_size_of(folder)})")
    _list_kept(plan, console)


def _list_kept(plan: UninstallPlan, console: Console) -> None:
    if plan.foreign:
        console.out(
            "These are in the folder of the app but are not part of it: they are NOT deleted, "
            "and the folder stays with them:"
        )
        for item in plan.foreign:
            console.out(f"  {item}")
    if plan.kept:
        console.out("These folders hold your own work and are NOT deleted:")
        for folder in plan.kept:
            console.out(f"  {folder}")
    if plan.caches:
        console.out(
            "These caches of the tools may hold files of earlier installs, but other programs "
            "may use them too: they are NOT deleted. Delete them yourself if nothing needs them:"
        )
        for folder in plan.caches:
            console.out(f"  {folder}")


def _confirmed(console: Console) -> bool:
    question = f"Close the app first. Type {_DELETE_WORD!r} to delete all this: "
    try:
        return console.ask(question).strip() == _DELETE_WORD
    except (EOFError, KeyboardInterrupt):  # no answer, or Ctrl-C at the question: a no
        return False


def _writable_then_again(function: Callable[..., object], path: str, _: BaseException) -> None:
    """A read-only file or folder (git objects in sd-scripts) is made writable, with the folder
    that holds it, and removed again: Windows refuses read-only files, Unix files in read-only
    folders. A second refusal stops the deletion with what is left. A link keeps its mode:
    chmod would follow it and change the file it points to, outside the app folder."""
    os.chmod(os.path.dirname(path), stat.S_IRWXU)
    if not os.path.islink(path):
        os.chmod(path, stat.S_IRWXU if os.path.isdir(path) else stat.S_IWRITE | stat.S_IREAD)
    function(path)


def remove_path(path: Path) -> None:
    """Delete `path`: a link (or a Windows junction) loses only itself, never its target."""
    if path.is_symlink():
        path.unlink()
    elif os.path.isjunction(path):
        os.rmdir(path)
    elif path.is_dir():
        shutil.rmtree(path, onexc=_writable_then_again)
    elif os.path.lexists(path):
        path.unlink()


def _left_message(problem: str, gone: list[Path], left: tuple[Path, ...]) -> str:
    parts = [problem]
    if gone:
        parts.append("Already deleted: " + ", ".join(str(path) for path in gone) + ".")
    parts.append(
        "Still there: " + ", ".join(str(path) for path in left) + ". The app may no longer "
        "start: delete them by hand, or start the launcher with --uninstall again."
    )
    return " ".join(parts)


def _delete(plan: UninstallPlan, console: Console) -> None:
    gone: list[Path] = []
    left = plan.deleted
    try:
        if plan.old.found:
            # The user's folders inside the old ones were refused by the plan (_check_kept).
            remove_old_data(plan.old, (plan.app_folder,))
            gone += plan.old.folders
        for path in (plan.data_folder, *plan.app_items):
            remove_path(path)
            gone.append(path)
    except (OSError, OldDataError) as exc:
        left = tuple(path for path in left if path not in gone)
        raise UninstallError(_left_message(f"Deleting stopped ({exc}).", gone, left)) from exc
    except KeyboardInterrupt as exc:
        left = tuple(path for path in left if path not in gone)
        raise UninstallError(_left_message("Deleting was interrupted.", gone, left)) from exc
    console.out("Deleted: " + ", ".join(str(path) for path in gone) + ".")
    _remove_menu_entry(plan, console)
    _remove_empty_app_folder(plan, console)


def _remove_menu_entry(plan: UninstallPlan, console: Console) -> None:
    """Last, and never a reason to stop: the app is gone, a dead entry is only untidy."""
    if plan.menu_entry is None:
        return
    try:
        remove_path(plan.menu_entry)
    except OSError as exc:
        console.out(f"The menu entry {str(plan.menu_entry)!r} stayed ({exc}): delete it by hand.")
        return
    console.out(f"Deleted the menu entry: {plan.menu_entry}.")


def _remove_empty_app_folder(plan: UninstallPlan, console: Console) -> None:
    if plan.git_checkout or plan.foreign:
        return
    try:
        if _inside(Path.cwd(), plan.app_folder):  # Windows cannot remove the folder one is in
            os.chdir(plan.app_folder.parent)
        plan.app_folder.rmdir()
    except OSError as exc:
        console.out(f"The empty folder {str(plan.app_folder)!r} stayed ({exc}): delete it by hand.")
        return
    console.out(f"Deleted: {plan.app_folder}.")


def uninstall_command(
    app_folder: Path,
    environment: Mapping[str, str],
    home: Path,
    platform: str,
    console: Console,
) -> None:
    """--uninstall: list, ask for the word "delete", then remove."""
    if not console.interactive:
        raise UninstallError(
            f"Uninstalling needs an answer: start the launcher with {UNINSTALL} from a terminal."
        )
    plan = plan_uninstall(app_folder, environment, home, platform)
    _list_plan(plan, console)
    if not _confirmed(console):
        console.out("Nothing was deleted.")
        return
    _delete(plan, console)
