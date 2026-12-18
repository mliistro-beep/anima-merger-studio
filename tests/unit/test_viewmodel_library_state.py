"""The state the Library page shows: folders, index, trainings, and what to say about them."""

import json
from pathlib import Path

import pytest

from anima_merger.library.index_file import save_index
from anima_merger.library.model import LibraryIndex, UserData
from anima_merger.runtime.settings import Settings, save_settings
from anima_merger.viewmodel.library_state import (
    LibraryState,
    first_scan_wanted,
    folders_changed,
    read_library,
    status_lines,
)
from tests.unit.library_index_helpers import facts, file_record, run_record


def state(folders: tuple[str, ...] = (), **index: object) -> LibraryState:
    built = LibraryIndex.model_validate_json(json.dumps(index, default=str))
    return LibraryState.of(tuple(Path(f) for f in folders), built, Path("/d/library.json"))


@pytest.fixture
def places(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(tmp_path / "data"))
    return tmp_path / "settings.json", tmp_path / "data" / "library.json"


def test_the_state_reads_the_folders_and_the_index(places: tuple[Path, Path]) -> None:
    settings_path, index_path = places
    save_settings(settings_path, Settings(library_dirs=(Path("/l"),)))
    save_index(index_path, LibraryIndex(files=(facts("/l/a/a.safetensors", "a"),)))

    read = read_library(settings_path)

    assert read.folders == (Path("/l"),) and read.index_path == index_path
    assert [run.name for run in read.runs] == ["a"]


def test_without_folders_the_index_is_still_read_for_the_waiting_data(
    places: tuple[Path, Path],
) -> None:
    settings_path, index_path = places
    data = UserData(note="n")
    save_index(index_path, LibraryIndex(file_data=(file_record("/l/x.safetensors", data),)))
    read = read_library(settings_path)
    assert read.folders == () and len(read.index.file_data) == 1


def test_folders_changed_compares_with_the_last_complete_scan() -> None:
    assert not folders_changed(state())
    assert folders_changed(state(("/l",)))
    same = state(("/l", "/m"), scanned_folders=["/m", "/l"], scanned_at_ns=1)
    assert not folders_changed(same)
    assert folders_changed(state(("/l",), scanned_folders=["/m"], scanned_at_ns=1))


def test_the_first_scan_is_wanted_only_after_the_first_folder() -> None:
    assert first_scan_wanted((), state(("/l",)))
    assert not first_scan_wanted((Path("/l"),), state(("/l", "/m")))
    assert not first_scan_wanted((), state())
    assert not first_scan_wanted((), state(("/l",), scanned_folders=["/l"], scanned_at_ns=1))


def test_the_status_says_what_there_is_and_what_to_do() -> None:
    assert "no folders" in status_lines(state())[0]

    never = status_lines(state(("/l",)))
    assert any("not scanned yet" in line for line in never)

    scanned = state(
        ("/l",),
        files=[facts("/l/a/a.safetensors", "a").model_dump()],
        runs=[run_record("/gone", "old").model_dump()],
        scanned_folders=["/l"],
        scanned_at_ns=1_700_000_000_000_000_000,
    )
    text = "\n".join(status_lines(scanned))
    assert "1 training, 1 file" in text and "Last scan: 2023-11-1" in text
    assert "1 record of your data waits" in text

    changed = state(("/l", "/m"), scanned_folders=["/l"], scanned_at_ns=1)
    assert any("folders changed" in line for line in status_lines(changed))


def test_a_saved_index_keeps_the_folders() -> None:
    before = state(("/l",))
    after = before.with_index(LibraryIndex(files=(facts("/l/a/a.safetensors", "a"),)))
    assert after.folders == before.folders and [run.name for run in after.runs] == ["a"]


def test_the_civitai_choice_is_read_with_the_folders_and_kept_after_a_save(
    tmp_path: Path,
) -> None:
    settings_path = tmp_path / "settings.json"
    save_settings(settings_path, Settings(data_dir=tmp_path / "data", civitai_sites="red"))
    state = read_library(settings_path)
    assert state.civitai == "red"
    assert state.with_index(LibraryIndex()).civitai == "red"


def test_a_training_made_only_of_copies_is_not_listed_and_the_status_says_so() -> None:
    sha = "a" * 64
    shown = state(
        ("/mine", "/krita"),
        files=[
            facts("/mine/x/x.safetensors", "x", sha256=sha).model_dump(mode="json"),
            facts("/krita/x/x.safetensors", "x", sha256=sha).model_dump(mode="json"),
        ],
    )

    assert [run.folder for run in shown.runs] == [Path("/mine/x")]
    assert shown.copies.others(Path("/mine/x/x.safetensors")) == (Path("/krita/x/x.safetensors"),)
    assert any("identical cop" in line for line in status_lines(shown))
