"""The user's data on the Library page: the form, saving, the chosen epoch, the waiting data.

Every change reads `library.json` again just before it writes (a scan in the Queue, or the
command, may have changed it meanwhile) and returns the index saved. The first change of a
training hashes one of its files to anchor the data (`library.edit`), so the page runs these
functions off the window's thread. The form holds every field: saving writes them all, on the
training or, with "only this file", on the selected file alone (an empty field there means:
the value of the training).
"""

from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.library.civitai_pictures import file_civitai_pictures
from anima_merger.library.edit import (
    DataChange,
    choose_cover,
    choose_epoch,
    clear_choice,
    clear_cover,
    forget_pending,
    set_file_data,
    set_run_data,
    split_words,
)
from anima_merger.library.index_file import index_lock, load_index, save_index
from anima_merger.library.model import (
    FileFacts,
    FileRecord,
    LibraryIndex,
    LoraType,
    RunRecord,
    UserData,
)
from anima_merger.library.moves import HashFn
from anima_merger.library.runs import Run, pending_files, pending_runs
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import validation_problems
from anima_merger.viewmodel.library_table import type_name


class LibraryFormError(AnimaMergerError):
    """A value of the form cannot be kept; the message says which and what to do."""


@dataclass(frozen=True)
class UserForm:
    type: LoraType | None = None
    triggers: str = ""  # comma-separated
    use_proposed: bool = True  # the words proposed from the file instead of `triggers`
    tags: str = ""
    note: str = ""


@dataclass(frozen=True)
class WaitingEntry:
    place: Path  # what `forget_waiting` takes to forget it alone
    text: str


def form_for(run: Run, record: FileRecord | None, *, only_this_file: bool) -> UserForm:
    """The form as saved: of the training, or of the selected file (its `record`)."""
    file_data = UserData() if record is None else record.data
    data = file_data if only_this_file else run.data
    return UserForm(
        type=data.type,
        triggers=", ".join(data.triggers or ()),
        use_proposed=data.triggers is None,
        tags=", ".join(data.tags),
        note=data.note,
    )


def proposed_text(facts: FileFacts) -> str:
    """The trigger words proposed from the file (probable)."""
    return ", ".join(facts.triggers)


def _change(form: UserForm) -> DataChange:
    return DataChange(
        type=form.type,
        triggers=None if form.use_proposed else split_words(form.triggers),
        tags=split_words(form.tags),
        note=form.note,
    )


def save_form(
    index_path: Path, path: Path, form: UserForm, only_this_file: bool, hash_file: HashFn
) -> LibraryIndex:
    """Write `form` on the training of the file at `path` (or on that file only)."""
    edit = set_file_data if only_this_file else set_run_data
    try:
        with index_lock(index_path):
            changed = edit(load_index(index_path), path, _change(form), hash_file)
            save_index(index_path, changed)
    except ValidationError as exc:
        raise LibraryFormError(
            t(
                "These values cannot be kept ({problems}). Use plain text without control "
                "characters, at most 64 words of 200 characters and a note of 4000 characters.",
                problems=validation_problems(exc),
            )
        ) from exc
    return changed


def set_choice(index_path: Path, path: Path, *, chosen: bool, hash_file: HashFn) -> LibraryIndex:
    """Make the file at `path` the chosen epoch of its training, or forget the choice."""
    with index_lock(index_path):
        index = load_index(index_path)
        changed = choose_epoch(index, path, hash_file) if chosen else clear_choice(index, path)
        save_index(index_path, changed)
    return changed


def set_cover(
    index_path: Path,
    path: Path,
    picture: Path | None,
    *,
    hash_file: HashFn,
    image_limit: int,
) -> LibraryIndex:
    """Make `picture` the cover of the training of the file at `path` (an image of Civitai up
    to `image_limit` too); None forgets it."""
    with index_lock(index_path):
        index = load_index(index_path)
        if picture is None:
            changed = clear_cover(index, path)
        else:
            root = RuntimePaths(index_path.parent).civitai_images_dir
            extra = file_civitai_pictures(index, path, root, image_limit)
            changed = choose_cover(index, path, picture, hash_file, extra=extra)
        save_index(index_path, changed)
    return changed


def _choices_text(record: RunRecord) -> str:
    """What a training record without data holds: its chosen epoch, its cover, or both."""
    if record.chosen is not None and record.cover is not None:
        return t("the chosen epoch and the cover only")
    if record.cover is not None:
        return t("the cover only")
    return t("the chosen epoch only")


def _data_text(data: UserData, empty: str = "") -> str:
    bits = [
        t("type {type}", type=type_name(data.type)) if data.type else "",
        t("triggers {words}", words=", ".join(data.triggers)) if data.triggers else "",
        t("tags {words}", words=", ".join(data.tags)) if data.tags else "",
        t("note '{note}'", note=data.note) if data.note else "",
    ]
    return "; ".join(bit for bit in bits if bit) or empty


def waiting_entries(index: LibraryIndex) -> tuple[WaitingEntry, ...]:
    """The data of the user that wait for a file that is gone."""
    runs = tuple(
        WaitingEntry(
            record.folder,
            t(
                "Training {name} in {folder}: {data}",
                name=record.name,
                folder=str(record.folder),
                data=_data_text(record.data, _choices_text(record)),
            ),
        )
        for record in pending_runs(index)
    )
    files = tuple(
        WaitingEntry(
            record.path,
            t("File {path}: {data}", path=str(record.path), data=_data_text(record.data)),
        )
        for record in pending_files(index)
    )
    return runs + files


def forget_waiting(index_path: Path, place: Path | None) -> tuple[LibraryIndex, int]:
    """Forget the waiting data under `place` (None: all of them); data with a file stay."""
    with index_lock(index_path):
        index, count = forget_pending(load_index(index_path), place)
        if count:
            save_index(index_path, index)
    return index, count
