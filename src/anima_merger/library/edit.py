"""Changes to the user's data in the index: on a training, on one file, the chosen epoch, the
cover.

Every function returns a new index. A record is created the first time something is written on a
training or a file, anchored on a file by its SHA-256 (`library.moves`): the hash already known
for that file, else computed once and kept in its facts. A record left with nothing in it (no
data and, for a training, no chosen epoch and no cover) is dropped. Pending data (whose file is
gone) stay until `forget_pending`. The file named must be in the index: scan the Library first.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message_t
from anima_merger.i18n import N_
from anima_merger.library.model import (
    Anchor,
    FileFacts,
    FileRecord,
    LibraryIndex,
    LoraType,
    RunRecord,
    UserData,
)
from anima_merger.library.moves import HashFn
from anima_merger.library.pictures_match import FoundPicture, pictures_of_run
from anima_merger.library.runs import Run, file_record_of, pending_files, pending_runs, run_of


class Keep(Enum):
    KEEP = "keep"


KEEP: Final = Keep.KEEP


class NotInLibrary(AnimaMergerError):
    """The file named is not in the index of the Library."""


@dataclass(frozen=True)
class DataChange:
    """The fields to change; `KEEP` leaves a field as it is."""

    type: LoraType | None | Keep = KEEP
    triggers: tuple[str, ...] | None | Keep = KEEP
    tags: tuple[str, ...] | Keep = KEEP
    note: str | Keep = KEEP

    def apply(self, data: UserData) -> UserData:
        return UserData(
            type=data.type if self.type is KEEP else self.type,
            triggers=data.triggers if self.triggers is KEEP else self.triggers,
            tags=data.tags if self.tags is KEEP else self.tags,
            note=data.note if self.note is KEEP else self.note,
        )


def split_words(text: str) -> tuple[str, ...]:
    """The words of a comma-separated text, each once, in the order given."""
    words = (word.strip() for word in text.split(","))
    return tuple(dict.fromkeys(word for word in words if word))


def not_in_library(path: Path) -> NotInLibrary:
    """The error for a file the index does not list, with what to do."""
    return NotInLibrary(
        message_t(
            path,
            N_("this file is not in the Library"),
            N_(
                "Add its folder to the Library and scan it (anima-merger library folders add "
                "FOLDER, then anima-merger library scan), or give a file the Library lists"
            ),
        )
    )


def not_a_picture_of_the_training(path: Path) -> NotInLibrary:
    """The error for a cover that shows another training, with what to do."""
    return NotInLibrary(
        message_t(
            path,
            N_("this picture does not show this training"),
            N_(
                "Choose one of the pictures shown for this training (anima-merger library show "
                "FILE lists them)"
            ),
        )
    )


def not_a_found_picture(path: Path) -> NotInLibrary:
    """The error for a cover that is not a picture the last scan found, with what to do."""
    return NotInLibrary(
        message_t(
            path,
            N_("this picture is not among the pictures found by Scan"),
            N_(
                "Scan the Library again (anima-merger library scan), then choose one of the "
                "pictures it shows for the training"
            ),
        )
    )


def _run(index: LibraryIndex, path: Path) -> Run:
    run = run_of(index, path)
    if run is None:
        raise not_in_library(path)
    return run


def _anchored(
    index: LibraryIndex, facts: FileFacts, hash_file: HashFn
) -> tuple[LibraryIndex, Anchor]:
    digest = facts.sha256
    if digest is None:
        digest = hash_file(facts.path)
        files = tuple(
            item.model_copy(update={"sha256": digest}) if item.path == facts.path else item
            for item in index.files
        )
        index = index.model_copy(update={"files": files})
    # size and date are those of the last scan: if the file changed since, the next scan reads
    # it again (other date) and `moves.reanchor` takes a new anchor
    anchor = Anchor(name=facts.name, size=facts.size, sha256=digest, mtime_ns=facts.mtime_ns)
    return index, anchor


def _with_run_record(index: LibraryIndex, run: Run, record: RunRecord | None) -> LibraryIndex:
    """The index with the record of `run` replaced (or added, or dropped when None/empty)."""
    others = tuple(r for r in index.runs if (r.folder, r.name) != (run.folder, run.name))
    if record is None or (record.data.is_empty and record.chosen is None and record.cover is None):
        return index.model_copy(update={"runs": others})
    if run.record is None:
        return index.model_copy(update={"runs": (*others, record)})
    runs = tuple(record if r == run.record else r for r in index.runs)
    return index.model_copy(update={"runs": runs})


def _run_record(index: LibraryIndex, run: Run, hash_file: HashFn) -> tuple[LibraryIndex, RunRecord]:
    if run.record is not None:
        return index, run.record
    index, anchor = _anchored(index, run.shown, hash_file)
    return index, RunRecord(folder=run.folder, name=run.name, anchor=anchor)


def set_run_data(
    index: LibraryIndex, path: Path, change: DataChange, hash_file: HashFn
) -> LibraryIndex:
    """The index with `change` applied to the data of the training of the file at `path`."""
    run = _run(index, path)
    index, record = _run_record(index, run, hash_file)
    changed = record.model_copy(update={"data": change.apply(record.data)})
    return _with_run_record(index, run, changed)


def choose_epoch(index: LibraryIndex, path: Path, hash_file: HashFn) -> LibraryIndex:
    """The index with the file at `path` as the chosen epoch of its training."""
    run = _run(index, path)
    index, record = _run_record(index, run, hash_file)
    return _with_run_record(index, run, record.model_copy(update={"chosen": path.name}))


def clear_choice(index: LibraryIndex, path: Path) -> LibraryIndex:
    """The index without a chosen epoch for the training of the file at `path`."""
    run = _run(index, path)
    if run.record is None:
        return index
    return _with_run_record(index, run, run.record.model_copy(update={"chosen": None}))


def choose_cover(
    index: LibraryIndex,
    path: Path,
    picture: Path,
    hash_file: HashFn,
    *,
    extra: tuple[FoundPicture, ...] = (),
) -> LibraryIndex:
    """The index with `picture` (found by the last scan, or one of `extra`: the images of
    Civitai of the training, `library.civitai_pictures`) as the cover of the training of the
    file at `path`."""
    run = _run(index, path)
    extra_paths = {item.picture.path for item in extra}
    if all(item.path != picture for item in index.pictures) and picture not in extra_paths:
        raise not_a_found_picture(picture)
    shown = (*pictures_of_run(index, run), *extra)
    if all(item.picture.path != picture for item in shown):
        raise not_a_picture_of_the_training(picture)
    index, record = _run_record(index, run, hash_file)
    return _with_run_record(index, run, record.model_copy(update={"cover": picture}))


def clear_cover(index: LibraryIndex, path: Path) -> LibraryIndex:
    """The index without a cover chosen for the training of the file at `path`."""
    run = _run(index, path)
    if run.record is None:
        return index
    return _with_run_record(index, run, run.record.model_copy(update={"cover": None}))


def set_file_data(
    index: LibraryIndex, path: Path, change: DataChange, hash_file: HashFn
) -> LibraryIndex:
    """The index with `change` applied to the data written on the file at `path` only."""
    facts = next((item for item in index.files if item.path == path), None)
    if facts is None:
        raise not_in_library(path)
    current = file_record_of(index, path)
    others = tuple(r for r in index.file_data if r.path != path)
    if current is None:
        index, anchor = _anchored(index, facts, hash_file)
        current = FileRecord(path=path, data=UserData(), anchor=anchor)
    data = change.apply(current.data)
    if data.is_empty:
        return index.model_copy(update={"file_data": others})
    return index.model_copy(
        update={"file_data": (*others, current.model_copy(update={"data": data}))}
    )


def _under(path: Path, place: Path) -> bool:
    return path == place or place in path.parents


def forget_pending(index: LibraryIndex, place: Path | None) -> tuple[LibraryIndex, int]:
    """The index without the pending data (all, or those of trainings and files under `place`),
    and how many records were dropped. Data whose file is still there are never touched."""
    runs = set(pending_runs(index))
    files = set(pending_files(index))
    if place is not None:
        runs = {
            r for r in runs if _under(r.folder, place) or _under(r.folder / r.anchor.name, place)
        }
        files = {r for r in files if _under(r.path, place)}
    updated = index.model_copy(
        update={
            "runs": tuple(r for r in index.runs if r not in runs),
            "file_data": tuple(r for r in index.file_data if r not in files),
        }
    )
    return updated, len(runs) + len(files)
