"""Adding files to the History from the window, and the files of the LoRA Library (no Qt)."""

import json
from pathlib import Path

import pytest

from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.history.add_file import AddOutcome
from anima_merger.history.journal import load_journal
from anima_merger.viewmodel.history_add import add_to_history, added_text, library_known
from tests.st_files import write_safetensors
from tests.unit.recipe_helpers import recipe_data


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(folder))
    return folder


def merged(folder: Path) -> Path:
    text = json.dumps(recipe_data())
    return write_safetensors(
        folder / "merged.safetensors", {"w": ("F32", (1,))}, metadata={RECIPE_KEY: text}
    )


def test_files_are_added_to_the_journal_of_the_data_folder(data_dir: Path, tmp_path: Path) -> None:
    model = merged(tmp_path)

    report = add_to_history(tmp_path / "settings.json", (model,))

    assert [o.status for o in report.outcomes] == ["added"]
    assert report.library_problem == ""
    assert len(load_journal(data_dir / "history.jsonl").entries) == 1
    assert (data_dir.stat().st_mode & 0o777) == 0o700


def test_a_damaged_library_is_said_and_the_files_still_added(
    data_dir: Path, tmp_path: Path
) -> None:
    data_dir.mkdir()
    (data_dir / "library.json").write_text("{bad")
    model = merged(tmp_path)

    report = add_to_history(tmp_path / "settings.json", (model,))

    assert [o.status for o in report.outcomes] == ["added"]
    assert "LoRA Library could not be read" in report.library_problem


def test_the_library_files_are_none_without_an_index(data_dir: Path, tmp_path: Path) -> None:
    assert library_known(tmp_path / "settings.json") == ((), "")


def test_the_text_counts_the_files_and_says_why_some_were_refused(tmp_path: Path) -> None:
    outcomes = (
        AddOutcome(tmp_path / "a.png", "added"),
        AddOutcome(tmp_path / "b.png", "added"),
        AddOutcome(tmp_path / "c.png", "already"),
        AddOutcome(tmp_path / "d.png", "refused", text="d.png: no settings"),
    )

    text = added_text(outcomes)

    assert "2 files were added" in text
    assert "1 file was in the History already" in text
    assert "d.png: no settings" in text


def test_nothing_chosen_says_nothing() -> None:
    assert added_text(()) == ""
