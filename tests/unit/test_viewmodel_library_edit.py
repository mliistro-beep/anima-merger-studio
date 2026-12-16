"""The user's data on the Library page: the form, saving, the chosen epoch, forgetting."""

from pathlib import Path

import pytest

from anima_merger.library.index_file import load_index, save_index
from anima_merger.library.model import LibraryIndex, PictureFacts, UserData
from anima_merger.library.runs import file_record_of, runs_of
from anima_merger.viewmodel.library_edit import (
    LibraryFormError,
    UserForm,
    forget_waiting,
    form_for,
    proposed_text,
    save_form,
    set_choice,
    set_cover,
    waiting_entries,
)
from tests.unit.library_index_helpers import SHA_A, facts, file_record, run_record

A1 = Path("/l/acl/acl-000001.safetensors")
A2 = Path("/l/acl/acl.safetensors")


def sha(path: Path) -> str:
    return "c" * 64


@pytest.fixture
def index_path(tmp_path: Path) -> Path:
    path = tmp_path / "library.json"
    save_index(
        path,
        LibraryIndex(
            files=(
                facts(str(A1), epoch=1),
                facts(str(A2), epoch=2, sha256=SHA_A, triggers=("acl", "girl")),
            )
        ),
    )
    return path


def test_the_form_of_a_training_without_data_proposes_the_words(index_path: Path) -> None:
    (run,) = runs_of(load_index(index_path))
    assert form_for(run, None, only_this_file=False) == UserForm()
    assert UserForm().use_proposed
    assert proposed_text(run.shown) == "acl, girl"


def test_saving_the_form_writes_on_the_training_and_reads_back(index_path: Path) -> None:
    form = UserForm(
        type="character",
        triggers="acl, alice, acl",
        use_proposed=False,
        tags="red, blue",
        note="best",
    )

    saved = save_form(index_path, A1, form, only_this_file=False, hash_file=sha)

    assert saved == load_index(index_path)
    (run,) = runs_of(saved)
    assert run.data == UserData(
        type="character", triggers=("acl", "alice"), tags=("red", "blue"), note="best"
    )
    assert form_for(run, None, only_this_file=False) == UserForm(
        type="character", triggers="acl, alice", use_proposed=False, tags="red, blue", note="best"
    )


def test_the_proposed_words_clear_the_user_words(index_path: Path) -> None:
    save_form(index_path, A1, UserForm(triggers="x", use_proposed=False), False, sha)
    saved = save_form(index_path, A1, UserForm(triggers="x", use_proposed=True), False, sha)
    assert saved.runs == ()  # nothing of the user is left: the record goes


def test_the_form_on_one_file_only(index_path: Path) -> None:
    save_form(index_path, A2, UserForm(note="training"), only_this_file=False, hash_file=sha)
    saved = save_form(index_path, A1, UserForm(note="epoch 1"), only_this_file=True, hash_file=sha)

    (run,) = runs_of(saved)
    record = file_record_of(saved, A1)
    assert record is not None and record.data == UserData(note="epoch 1")
    assert form_for(run, record, only_this_file=True) == UserForm(note="epoch 1")
    assert form_for(run, None, only_this_file=True) == UserForm()
    assert form_for(run, record, only_this_file=False).note == "training"


def test_a_value_that_cannot_be_kept_is_an_error_that_says_what_to_do(index_path: Path) -> None:
    before = index_path.read_bytes()
    with pytest.raises(LibraryFormError, match="control characters") as caught:
        save_form(index_path, A1, UserForm(note="a\x07b"), only_this_file=False, hash_file=sha)
    assert "note" in str(caught.value)
    assert index_path.read_bytes() == before


def test_the_chosen_epoch_is_set_and_cleared(index_path: Path) -> None:
    chosen = set_choice(index_path, A1, chosen=True, hash_file=sha)
    assert runs_of(chosen)[0].shown.path == A1
    cleared = set_choice(index_path, A1, chosen=False, hash_file=sha)
    assert runs_of(cleared)[0].shown.path == A2


def test_waiting_data_are_listed_and_forgotten(tmp_path: Path) -> None:
    path = tmp_path / "library.json"
    save_index(
        path,
        LibraryIndex(
            runs=(run_record("/l/old", "old", data=UserData(type="style", note="n")),),
            file_data=(file_record("/l/x/x.safetensors", UserData(tags=("t",))),),
        ),
    )

    entries = waiting_entries(load_index(path))

    assert [(entry.place, entry.text) for entry in entries] == [
        (Path("/l/old"), "Training old in /l/old: type Style; note 'n'"),
        (Path("/l/x/x.safetensors"), "File /l/x/x.safetensors: tags t"),
    ]
    index, count = forget_waiting(path, Path("/l/old"))
    assert count == 1 and index == load_index(path) and index.runs == ()
    index, count = forget_waiting(path, None)
    assert count == 1 and index.file_data == ()
    before = path.read_bytes()
    assert forget_waiting(path, None)[1] == 0 and path.read_bytes() == before


def test_the_cover_is_set_and_cleared(index_path: Path) -> None:
    picture = Path("/l/acl/acl.png")
    index = load_index(index_path)
    found = PictureFacts(path=picture, size=1, mtime_ns=1, kind="beside")
    save_index(index_path, index.model_copy(update={"pictures": (found,)}))

    covered = set_cover(index_path, A1, picture, hash_file=sha, image_limit=2)

    record = runs_of(covered)[0].record
    assert record is not None and record.cover == picture
    assert set_cover(index_path, A1, None, hash_file=sha, image_limit=2).runs == ()


def test_a_waiting_training_with_a_cover_only_says_so(tmp_path: Path) -> None:
    path = tmp_path / "library.json"
    record = run_record("/l/old", "old", data=UserData()).model_copy(
        update={"cover": Path("/p/a.png")}
    )
    save_index(path, LibraryIndex(runs=(record,)))

    (entry,) = waiting_entries(load_index(path))

    assert entry.text == "Training old in /l/old: the cover only"
