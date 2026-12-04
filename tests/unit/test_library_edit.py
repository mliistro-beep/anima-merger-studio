"""The user's data: written on a training or on one file, the chosen epoch, forgetting."""

from pathlib import Path

import pytest

from anima_merger.library.edit import (
    KEEP,
    DataChange,
    NotInLibrary,
    choose_epoch,
    clear_choice,
    forget_pending,
    set_file_data,
    set_run_data,
)
from anima_merger.library.model import LibraryIndex, UserData
from anima_merger.library.runs import pending_runs, runs_of
from tests.unit.library_index_helpers import SHA_B, facts, file_record, run_record

A1 = "/l/acl/acl-000001.safetensors"
A2 = "/l/acl/acl.safetensors"


def index() -> LibraryIndex:
    return LibraryIndex(
        files=(facts(A1, epoch=1, size=50), facts(A2, epoch=2, size=60, sha256=SHA_B))
    )


class Hasher:
    def __init__(self) -> None:
        self.paths: list[Path] = []

    def __call__(self, path: Path) -> str:
        self.paths.append(path)
        return "d" * 64


def test_a_change_keeps_what_it_does_not_name() -> None:
    data = UserData(type="style", triggers=("a",), tags=("t",), note="n")
    assert DataChange().apply(data) == data
    assert DataChange(type=None, note="new").apply(data) == UserData(
        type=None, triggers=("a",), tags=("t",), note="new"
    )
    assert DataChange(triggers=None, tags=()).apply(data).triggers is None
    assert KEEP is DataChange().type


def test_data_written_on_a_training_create_its_record_anchored_on_the_shown_file() -> None:
    hasher = Hasher()

    updated = set_run_data(index(), Path(A1), DataChange(type="character"), hasher)

    (record,) = updated.runs
    assert record.folder == Path("/l/acl") and record.name == "acl"
    assert record.data == UserData(type="character")
    assert record.anchor.name == "acl.safetensors" and record.anchor.size == 60
    assert record.anchor.sha256 == SHA_B and hasher.paths == []  # the known hash is used


def test_a_training_without_a_known_hash_is_hashed_once_and_the_hash_kept() -> None:
    plain = LibraryIndex(files=(facts(A1, epoch=1),))
    hasher = Hasher()
    updated = set_run_data(plain, Path(A1), DataChange(note="x"), hasher)
    assert hasher.paths == [Path(A1)] and updated.files[0].sha256 == "d" * 64


def test_data_on_an_existing_record_are_changed_in_place() -> None:
    start = index().model_copy(update={"runs": (run_record("/l/acl"),)})
    updated = set_run_data(start, Path(A2), DataChange(tags=("red",)), Hasher())
    assert updated.runs[0].data == UserData(type="character", tags=("red",))
    assert updated.runs[0].anchor == start.runs[0].anchor


def test_emptying_the_data_of_a_training_without_choice_drops_its_record() -> None:
    start = index().model_copy(update={"runs": (run_record("/l/acl"),)})
    assert set_run_data(start, Path(A2), DataChange(type=None), Hasher()).runs == ()
    chosen = index().model_copy(
        update={"runs": (run_record("/l/acl", chosen="acl-000001.safetensors"),)}
    )
    assert len(set_run_data(chosen, Path(A2), DataChange(type=None), Hasher()).runs) == 1


def test_data_written_on_one_file_go_to_that_file_only() -> None:
    updated = set_file_data(index(), Path(A1), DataChange(note="best epoch"), Hasher())
    (record,) = updated.file_data
    assert record.path == Path(A1) and record.data == UserData(note="best epoch")
    assert record.anchor.name == "acl-000001.safetensors" and record.anchor.size == 50
    assert set_file_data(updated, Path(A1), DataChange(note=""), Hasher()).file_data == ()
    again = set_file_data(updated, Path(A1), DataChange(tags=("x",)), Hasher())
    assert again.file_data[0].data == UserData(tags=("x",), note="best epoch")


def test_the_chosen_epoch_is_kept_on_the_training() -> None:
    updated = choose_epoch(index(), Path(A1), Hasher())
    (run,) = runs_of(updated)
    assert run.chosen is not None and run.chosen.path == Path(A1)
    cleared = clear_choice(updated, Path(A2))
    assert runs_of(cleared)[0].chosen is None and cleared.runs == ()  # nothing else was written
    assert clear_choice(index(), Path(A2)) == index()


def test_a_file_outside_the_library_is_an_error_that_says_to_scan() -> None:
    with pytest.raises(NotInLibrary, match="scan"):
        set_run_data(index(), Path("/elsewhere/x.safetensors"), DataChange(note="x"), Hasher())
    with pytest.raises(NotInLibrary):
        set_file_data(index(), Path("/elsewhere/x.safetensors"), DataChange(note="x"), Hasher())
    with pytest.raises(NotInLibrary):
        choose_epoch(index(), Path("/elsewhere/x.safetensors"), Hasher())
    with pytest.raises(NotInLibrary):
        clear_choice(index(), Path("/elsewhere/x.safetensors"))


def test_pending_data_are_forgotten_all_or_by_place() -> None:
    start = index().model_copy(
        update={
            "runs": (run_record("/l/acl"), run_record("/l/old", "old"), run_record("/l/x", "x")),
            "file_data": (
                file_record("/l/old/old.safetensors", UserData(note="gone")),
                file_record(A1, UserData(note="here")),
            ),
        }
    )

    by_place, count = forget_pending(start, Path("/l/old"))
    assert count == 2 and [r.name for r in pending_runs(by_place)] == ["x"]
    assert len(by_place.file_data) == 1

    everything, count = forget_pending(start, None)
    assert count == 3 and pending_runs(everything) == ()
    assert [r.name for r in everything.runs] == ["acl"] and len(everything.file_data) == 1

    by_file, count = forget_pending(start, Path("/l/old/old.safetensors"))
    assert count == 1 and len(by_file.runs) == 3
