"""runs_of and the user data in force: epochs grouped by training, data of a run and of a file."""

from pathlib import Path

from anima_merger.library.model import LibraryIndex, UserData
from anima_merger.library.runs import (
    data_in_force,
    file_record_of,
    pending_files,
    pending_runs,
    run_of,
    runs_of,
    trigger_words,
)
from tests.unit.library_index_helpers import facts, file_record, run_record


def test_epochs_of_one_training_make_one_run_in_epoch_order() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/acl/acl.safetensors", epoch=3),
            facts("/l/acl/acl-000001.safetensors", epoch=1, suffix=1),
            facts("/l/acl/acl-000002.safetensors", epoch=2, suffix=2),
            facts("/l/acl/other.safetensors", "other"),
            facts("/l/zz/acl.safetensors"),
        )
    )

    runs = runs_of(index)

    assert [(run.name, run.folder) for run in runs] == [
        ("acl", Path("/l/acl")),
        ("acl", Path("/l/zz")),
        ("other", Path("/l/acl")),
    ]
    assert [f.name for f in runs[0].files] == [
        "acl-000001.safetensors",
        "acl-000002.safetensors",
        "acl.safetensors",
    ]
    assert runs[0].shown.name == "acl.safetensors" and runs[0].record is None
    assert runs[0].data == UserData() and runs[0].chosen is None


def test_without_epochs_the_suffix_orders_and_the_final_file_comes_last() -> None:
    index = LibraryIndex(
        files=(
            facts("/l/s/s.safetensors", "s"),
            facts("/l/s/s-000010.safetensors", "s", suffix=10),
            facts("/l/s/s-000002.safetensors", "s", suffix=2),
        )
    )
    (run,) = runs_of(index)
    assert [f.name for f in run.files] == [
        "s-000002.safetensors",
        "s-000010.safetensors",
        "s.safetensors",
    ]


def test_the_chosen_epoch_is_shown_and_a_vanished_choice_falls_back_to_the_last() -> None:
    files = (
        facts("/l/acl/acl-000001.safetensors", epoch=1),
        facts("/l/acl/acl.safetensors", epoch=2),
    )
    chosen = LibraryIndex(
        files=files, runs=(run_record("/l/acl", chosen="acl-000001.safetensors"),)
    )
    (run,) = runs_of(chosen)
    assert run.shown.name == "acl-000001.safetensors" and run.chosen == run.shown
    assert run.data.type == "character"

    gone = LibraryIndex(files=files, runs=(run_record("/l/acl", chosen="acl-000009.safetensors"),))
    (run,) = runs_of(gone)
    assert run.shown.name == "acl.safetensors" and run.chosen is None


def test_run_of_finds_the_run_of_a_file() -> None:
    index = LibraryIndex(files=(facts("/l/acl/acl.safetensors"), facts("/l/b/b.safetensors", "b")))
    run = run_of(index, Path("/l/b/b.safetensors"))
    assert run is not None and run.name == "b"
    assert run_of(index, Path("/l/none.safetensors")) is None


def test_the_data_of_a_file_override_those_of_its_run_field_by_field() -> None:
    run_data = UserData(type="character", triggers=("acl",), tags=("red",), note="run note")
    file_data = UserData(type="style", tags=("blue",))

    merged = data_in_force(run_data, file_data)

    assert merged == UserData(type="style", triggers=("acl",), tags=("blue",), note="run note")
    assert data_in_force(run_data, None) == run_data


def test_the_trigger_words_are_the_users_else_those_proposed_from_the_file() -> None:
    proposed = facts("/l/a.safetensors", triggers=("acl", "aclx"))
    assert trigger_words(UserData(), proposed) == (("acl", "aclx"), "file")
    assert trigger_words(UserData(triggers=("mine",)), proposed) == (("mine",), "user")
    assert trigger_words(UserData(triggers=()), proposed) == ((), "user")


def test_records_whose_files_are_gone_are_pending() -> None:
    index = LibraryIndex(
        files=(facts("/l/acl/acl.safetensors"),),
        runs=(run_record("/l/acl"), run_record("/l/old", "old")),
        file_data=(
            file_record("/l/acl/acl.safetensors", UserData(note="here")),
            file_record("/l/acl/gone.safetensors", UserData(note="gone")),
        ),
    )
    assert [r.name for r in pending_runs(index)] == ["old"]
    assert [r.path.name for r in pending_files(index)] == ["gone.safetensors"]
    found = file_record_of(index, Path("/l/acl/acl.safetensors"))
    assert found is not None and found.data.note == "here"
    assert file_record_of(index, Path("/l/x.safetensors")) is None
