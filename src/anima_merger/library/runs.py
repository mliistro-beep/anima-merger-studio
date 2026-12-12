"""The trainings of the Library: the files grouped with their epochs, and the user data in force.

A training ("run") is the set of files in one folder with the same `run_name` (`ss_output_name`,
else the file name without the `-0000NN` suffix). Its files are ordered by `ss_epoch`, else by
the suffix, and a file with neither (the final file of kohya) comes last. The file shown for a
run is the epoch the user chose, else the last one. The user data of a file override those of its
run field by field: a type, trigger words, tags or a note written on the file win.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from anima_merger.library.model import FileFacts, FileRecord, LibraryIndex, RunRecord, UserData

_LAST: Final = 1 << 62  # the place of a file without epoch and suffix: after the others

RunKey = tuple[Path, str]


@dataclass(frozen=True)
class Run:
    """One training: its folder, its name, its files in epoch order and the user's record."""

    folder: Path
    name: str
    files: tuple[FileFacts, ...]
    record: RunRecord | None

    @property
    def data(self) -> UserData:
        return UserData() if self.record is None else self.record.data

    @property
    def chosen(self) -> FileFacts | None:
        """The epoch the user chose, when that file is still there."""
        name = None if self.record is None else self.record.chosen
        return next((item for item in self.files if item.name == name), None)

    @property
    def shown(self) -> FileFacts:
        return self.chosen or self.files[-1]


def run_key(facts: FileFacts) -> RunKey:
    return facts.path.parent, facts.run_name


def _epoch_order(facts: FileFacts) -> tuple[int, str]:
    number = facts.epoch if facts.epoch is not None else facts.suffix
    return (_LAST if number is None else number), facts.name


def runs_of(index: LibraryIndex) -> tuple[Run, ...]:
    """The runs of the index, by name (case ignored) and then by folder."""
    grouped: dict[RunKey, list[FileFacts]] = defaultdict(list)
    for item in index.files:
        grouped[run_key(item)].append(item)
    records = {(record.folder, record.name): record for record in index.runs}
    runs = [
        Run(folder, name, tuple(sorted(files, key=_epoch_order)), records.get((folder, name)))
        for (folder, name), files in grouped.items()
    ]
    return tuple(sorted(runs, key=lambda run: (run.name.casefold(), run.name, str(run.folder))))


def run_of(index: LibraryIndex, path: Path) -> Run | None:
    """The run of the file at `path` (as the index lists it), or None."""
    facts = next((item for item in index.files if item.path == path), None)
    if facts is None:
        return None
    key = run_key(facts)
    return next(run for run in runs_of(index) if (run.folder, run.name) == key)


def file_record_of(index: LibraryIndex, path: Path) -> FileRecord | None:
    return next((record for record in index.file_data if record.path == path), None)


def data_in_force(run_data: UserData, file_data: UserData | None) -> UserData:
    """The data of a file: those written on the file win, field by field, over its run's."""
    if file_data is None:
        return run_data
    return UserData(
        type=file_data.type if file_data.type is not None else run_data.type,
        triggers=file_data.triggers if file_data.triggers is not None else run_data.triggers,
        tags=file_data.tags or run_data.tags,
        note=file_data.note or run_data.note,
    )


def trigger_words(
    data: UserData, facts: FileFacts
) -> tuple[tuple[str, ...], Literal["user", "file"]]:
    """The trigger words to use and where they come from (written by the user, or proposed)."""
    if data.triggers is not None:
        return data.triggers, "user"
    return facts.triggers, "file"


def _keys(files: Iterable[FileFacts]) -> set[RunKey]:
    return {run_key(item) for item in files}


def pending_runs(index: LibraryIndex) -> tuple[RunRecord, ...]:
    """The run records whose training has no file in the index any more."""
    present = _keys(index.files)
    return tuple(record for record in index.runs if (record.folder, record.name) not in present)


def pending_files(index: LibraryIndex) -> tuple[FileRecord, ...]:
    """The file records whose file is not in the index any more."""
    present = {item.path for item in index.files}
    return tuple(record for record in index.file_data if record.path not in present)
