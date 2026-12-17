"""What the launcher asks about the data of an earlier version (M5r9c), and its three options.

On the first start from `launcher.py`, when the folders of an earlier version exist and the
data folder of the app has no settings yet, the launcher lists them and asks whether to copy
them. After a copy it offers to delete the old folders (no is the default: nothing is deleted
without a clear yes; when nothing was copied, the word "delete" must be typed). Without a
terminal to answer in, it stops and names the options:

    --move-old-data    copy the old data, then start
    --start-fresh      start without them (they stay where they are)
    --remove-old-data  delete the old folders, after a question, and do not start

Texts in English: the launcher runs before the venv, and the translations need pydantic.
Standard library only.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.bootstrap.old_data import (
    OldData,
    OldDataError,
    copy_old_data,
    links_into,
    mark_skipped,
    question_due,
    remove_old_data,
    was_copied,
)
from anima_merger.runtime.data_dir import APP_CONFIG_FOLDER, SETTINGS_FILE_NAME

MOVE: Final = "--move-old-data"
FRESH: Final = "--start-fresh"
REMOVE: Final = "--remove-old-data"
OPTIONS: Final = (MOVE, FRESH, REMOVE)
_YES: Final = frozenset({"y", "yes", "s", "si", "sì"})
_NO: Final = frozenset({"n", "no"})
_MAX_QUESTIONS: Final = 5
_DELETE_WORD: Final = "delete"

WriteFn = Callable[[str], None]
AskFn = Callable[[str], str]  # the answer, EOFError when none can come


@dataclass(frozen=True, slots=True)
class Console:
    out: WriteFn
    err: WriteFn
    ask: AskFn
    interactive: bool
    caches: tuple[Path, ...] = ()


def _megabytes(size: int) -> str:
    return f"{size / 2**20:,.0f} MB" if size < 2**30 else f"{size / 2**30:,.1f} GB"


def _answer(console: Console, question: str, default: bool | None) -> bool | None:
    """True for yes, False for no, `default` for an empty answer, None when none came."""
    for _ in range(_MAX_QUESTIONS):
        try:
            reply = console.ask(question).strip().casefold()
        except EOFError:
            return None
        if reply in _YES:
            return True
        if reply in _NO:
            return False
        if not reply and default is not None:
            return default
        console.out("Please answer y (yes) or n (no).")
    return None


def _no_answer_error() -> OldDataError:
    return OldDataError(
        "The data of an earlier version were found, and the launcher cannot ask what to do with "
        f"them here. Start it from a terminal to answer, or start it with {MOVE} to copy them "
        f"into the app, or with {FRESH} to start without them."
    )


def settle_old_data(  # noqa: PLR0913 - the protected folders travel with the answers
    old: OldData,
    new_root: Path,
    console: Console,
    option: str | None,
    protected: tuple[Path, ...],
) -> None:
    """Copy or leave the old data, as `option` (MOVE, FRESH or None) or the user says; never
    remove a `protected` folder (the data folder in use, the folder of the app)."""
    if option == FRESH:
        mark_skipped(new_root)
        return
    if option == MOVE:
        _move(old, new_root, console, protected)
        return
    if not question_due(old, new_root):
        return
    _describe(old, new_root, console)
    if not console.interactive:
        raise _no_answer_error()
    answer = _answer(console, f"Copy these data into {str(new_root)!r}? [y/n] ", None)
    if answer is None:
        raise _no_answer_error()
    if answer:
        _copy_then_offer_removal(old, new_root, console, protected)
        return
    mark_skipped(new_root)
    console.out(
        "Starting without them: they stay where they are. To copy them later, start the "
        f"launcher with {MOVE}; to delete them, with {REMOVE}."
    )


def _describe(old: OldData, new_root: Path, console: Console) -> None:
    console.out("The data of an earlier version of the app were found in:")
    for folder in old.folders:
        console.out(f"  {folder}")
    console.out(
        f"The app now keeps all its data in its own folder, {str(new_root)!r}. The Library, the "
        f"History, the logs, the downloaded models and the settings ({_megabytes(old.copy_size)}) "
        "can be copied there. The Python environment is not copied: it is installed again "
        "(several GB to download). Images you generated stay where they are."
    )


def _move(old: OldData, new_root: Path, console: Console, protected: tuple[Path, ...]) -> None:
    if was_copied(new_root):
        console.out(f"The data of the earlier version are already in {str(new_root)!r}.")
        return
    if not old.found:
        raise OldDataError(
            f"There are no data of an earlier version to copy; start without {MOVE}."
        )
    settings = new_root / APP_CONFIG_FOLDER / SETTINGS_FILE_NAME
    if settings.exists():
        raise OldDataError(
            f"The app already has its own settings in {str(settings)!r}: copying the old data "
            "would replace them, its Library and its History. Nothing was copied. To copy them "
            "anyway, rename that file first."
        )
    _describe(old, new_root, console)
    _copy_then_offer_removal(old, new_root, console, protected)


def _copy_then_offer_removal(
    old: OldData, new_root: Path, console: Console, protected: tuple[Path, ...]
) -> None:
    copy_old_data(old, new_root)
    console.out(f"Copied into {str(new_root)!r}.")
    if not (console.interactive and _offer_removal(old, new_root, console, protected)):
        console.out(
            f"The old folders were kept. To delete them later, start the launcher with {REMOVE}."
        )


def _offer_removal(
    old: OldData, new_root: Path, console: Console, protected: tuple[Path, ...]
) -> bool:
    """Ask, then remove the old folders; True when they were removed."""
    links = links_into(old, new_root)
    if links:
        console.out("Some copied files are links into the old folders, and would break:")
        for link in links:
            console.out(f"  {link}")
        console.out("Replace them with the files they point to before deleting the old folders.")
        return False
    copied = was_copied(new_root)
    _list_removal(old, console, copied=copied)
    size = _megabytes(old.total_size)
    if copied:
        question = f"Delete the old folders now ({size})? This cannot be undone. [y/N] "
        if not _answer(console, question, False):
            return False
    else:
        question = f"Type {_DELETE_WORD} to delete them ({size}), anything else to keep them: "
        try:
            if console.ask(question).strip().casefold() != _DELETE_WORD:
                return False
        except EOFError:
            return False
    remove_old_data(old, protected)
    _removed(old, console)
    return True


def _list_removal(old: OldData, console: Console, *, copied: bool) -> None:
    console.out("The old folders are:")
    for folder in old.folders:
        console.out(f"  {folder}")
    if not copied:
        console.out(
            "Their data were NOT copied into the app: the Library, the History, the settings and "
            "the downloaded models in them would be lost."
        )
    left = old.not_copied()
    if left:
        console.out("These are in them too, are not copied, and would be deleted as well:")
        for item in left:
            console.out(f"  {item}")
    console.out(
        "Keep them if you still use a copy of the app installed in another way: it reads its "
        "data from there."
    )


def _removed(old: OldData, console: Console) -> None:
    console.out("Deleted: " + ", ".join(str(folder) for folder in old.folders) + ".")
    if not console.caches:
        return
    console.out(
        "Earlier installs may also have left files in these caches of the tools, which other "
        "programs may use too. Delete them yourself if nothing else needs them:"
    )
    for folder in console.caches:
        console.out(f"  {folder}")


def remove_command(
    old: OldData, new_root: Path, console: Console, protected: tuple[Path, ...]
) -> None:
    """--remove-old-data: delete the old folders after a clear answer."""
    if not old.found:
        console.out("There are no data of an earlier version to delete.")
        return
    if not console.interactive:
        raise OldDataError(
            f"Deleting the old folders needs an answer: start the launcher with {REMOVE} from a "
            "terminal."
        )
    if not _offer_removal(old, new_root, console, protected):
        console.out("Nothing was deleted.")
