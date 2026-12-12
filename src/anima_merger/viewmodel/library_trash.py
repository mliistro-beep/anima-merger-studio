"""Moving epochs of a training to the trash, from the Library page (no Qt).

Only files of the training the page shows are ever moved, and only to the trash of the system:
nothing is deleted, the user can put a file back from the trash. The chosen epoch is never moved
(choose another one first). A file with data of its own (written with "Only this file") is said
in the question: its data then wait, like those of any file that is gone. `trash_files` takes the
function that moves one file (Qt's `QFile.moveToTrash` in the window, a fake in the tests), then
drops the moved files from the index, read again just before it is saved.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_format import format_size
from anima_merger.i18n import t, tn
from anima_merger.library.index_file import (
    LibraryIndexError,
    index_lock,
    load_index,
    save_index,
)
from anima_merger.library.model import FileFacts, LibraryIndex
from anima_merger.library.runs import Run, file_record_of, runs_of


@dataclass(frozen=True)
class TrashPlan:
    """The files to move, the chosen epoch kept, and those of the files with data of their own."""

    files: tuple[FileFacts, ...]
    kept_chosen: FileFacts | None
    with_data: tuple[FileFacts, ...]
    takes_all: bool = False  # no epoch of the training is left

    @property
    def size(self) -> int:
        return sum(item.size for item in self.files)


@dataclass(frozen=True)
class TrashOutcome:
    index: LibraryIndex | None  # None when the index was not changed
    moved: tuple[Path, ...]
    failed: tuple[Path, ...]
    index_problem: str = ""  # why the index could not be written after a move


def trash_plan(index: LibraryIndex, run: Run, paths: Sequence[Path]) -> TrashPlan:
    """What moving the files `paths` of `run` would do; files not of `run` are left out."""
    chosen = run.chosen
    wanted = set(paths)
    files = tuple(item for item in run.files if item.path in wanted and item != chosen)
    kept = chosen if chosen is not None and chosen.path in wanted else None
    with_data = tuple(item for item in files if file_record_of(index, item.path) is not None)
    return TrashPlan(files, kept, with_data, takes_all=bool(files) and len(files) == len(run.files))


def others_of(run: Run, path: Path) -> tuple[Path, ...]:
    """Every epoch of `run` but the one at `path` (Keep only this epoch)."""
    return tuple(item.path for item in run.files if item.path != path)


def trash_question(plan: TrashPlan, uses: Sequence[str] = ()) -> str:
    """The question asked before the files of `plan` go to the trash; `uses` are the lines about
    files that served to make files of this app (`library_trash_sources`)."""
    lines = [
        tn(
            "Move {count} file ({size}) to the trash?",
            "Move {count} files ({size}) to the trash?",
            len(plan.files),
            size=format_size(plan.size),
        )
    ]
    data = {item.path for item in plan.with_data}
    for item in plan.files:
        name = item.path.name
        lines.append(
            t("- {name}: your data on this file will wait", name=name)
            if item.path in data
            else f"- {name}"
        )
    if plan.takes_all:
        lines.append(
            t(
                "No epoch of this training is left: it leaves the Library, and your data on it "
                "wait until a file of it is found again."
            )
        )
    if plan.kept_chosen is not None:
        lines.append(
            t("The chosen epoch {name} stays where it is.", name=plan.kept_chosen.path.name)
        )
    lines.extend(uses)
    lines.append(
        t(
            "Nothing is deleted: you can put the files back from the trash. The space is freed "
            "when the trash is emptied."
        )
    )
    return "\n".join(lines)


def nothing_text(plan: TrashPlan) -> str:
    """Why nothing is to be moved (`plan.files` is empty)."""
    if plan.kept_chosen is not None:
        return t(
            "{name} is the chosen epoch, so it is not moved. Choose another epoch first, or press "
            "Show the last epoch.",
            name=plan.kept_chosen.path.name,
        )
    return t("There is no other epoch to move.")


def _movable(index: LibraryIndex, paths: Sequence[Path]) -> set[Path]:
    """The paths that the index, read again now, still lists, without any chosen epoch: a
    change made meanwhile (another window, the command) is not overruled."""
    listed = {item.path for item in index.files}
    chosen = {run.chosen.path for run in runs_of(index) if run.chosen is not None}
    return {path for path in paths if path in listed and path not in chosen}


def trash_files(
    index_path: Path, paths: Sequence[Path], trash: Callable[[Path], bool]
) -> TrashOutcome:
    """Move each file of `paths` that the index still lists (never a chosen epoch) and that is
    still a file, with `trash`; then drop the moved ones from the index, read again just before
    it is saved. A file that cannot be moved is in `failed`. When the index cannot be written
    after a move, `index_problem` says why: the files are in the trash all the same."""
    movable = _movable(load_index(index_path), paths)
    moved: list[Path] = []
    failed: list[Path] = []
    for path in paths:
        (moved if path in movable and path.is_file() and trash(path) else failed).append(path)
    if not moved:
        return TrashOutcome(None, (), tuple(failed))
    gone = set(moved)
    try:
        with index_lock(index_path):
            index = load_index(index_path)
            changed = index.model_copy(
                update={"files": tuple(item for item in index.files if item.path not in gone)}
            )
            save_index(index_path, changed)
    except LibraryIndexError as exc:
        return TrashOutcome(None, tuple(moved), tuple(failed), index_problem=str(exc))
    return TrashOutcome(changed, tuple(moved), tuple(failed))


def trash_end_text(outcome: TrashOutcome) -> tuple[str, bool]:
    """What to say after a move to the trash, and whether it is an error."""
    if not outcome.moved:
        return (
            t(
                "Nothing was moved: this system has no trash for these files, or they cannot be "
                "moved (they may be read-only, or gone). Move them with your file manager if you "
                "want."
            ),
            True,
        )
    done = tn(
        "{count} file moved to the trash.", "{count} files moved to the trash.", len(outcome.moved)
    )
    if outcome.index_problem:
        return (
            t(
                "{done} The Library could not be updated ({problem}): it still lists them until "
                "the next scan. Press Scan.",
                done=done,
                problem=outcome.index_problem,
            ),
            True,
        )
    if not outcome.failed:
        return done, False
    names = ", ".join(path.name for path in outcome.failed)
    return t("{done} These could not be moved: {names}.", done=done, names=names), True
