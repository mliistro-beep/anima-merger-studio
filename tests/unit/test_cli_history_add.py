"""`anima-merger history add FILE...`: files made before the History, or by other programs, added
to it; and how the list and the detail show such an entry."""

import json
import os
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.history.journal import load_journal
from tests.st_files import write_safetensors
from tests.unit.recipe_helpers import recipe_data
from tests.unit.test_png_settings import _png_with_text


@pytest.fixture
def journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(folder))
    return folder / "history.jsonl"


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["history", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def merged(tmp_path: Path) -> Path:
    text = json.dumps(recipe_data())
    return write_safetensors(
        tmp_path / "merged.safetensors", {"w": ("F32", (1,))}, metadata={RECIPE_KEY: text}
    )


def test_files_are_added_and_said(
    journal: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = merged(tmp_path)
    picture = tmp_path / "pic.png"
    picture.write_bytes(_png_with_text("parameters", "a cat\nSteps: 9"))

    code, out, err = run(capsys, "add", str(model), str(picture))

    assert (code, err) == (0, "")
    assert f"Added: {model} (merge)" in out
    assert f"Added: {picture} (generate)" in out
    assert len(load_journal(journal).entries) == 2


def test_a_file_added_twice_is_said_once_more(
    journal: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = merged(tmp_path)
    run(capsys, "add", str(model))

    code, out, _err = run(capsys, "add", str(model))

    assert code == 0
    assert f"Already in the History: {model}" in out


def test_a_refused_file_is_exit_1_and_the_others_are_added(
    journal: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = merged(tmp_path)
    plain = write_safetensors(tmp_path / "plain.safetensors", {"w": ("F32", (1,))})

    code, out, err = run(capsys, "add", str(plain), str(model))

    assert code == 1
    assert "Not added" in err and "no recipe" in err
    assert f"Added: {model}" in out


def test_a_relative_path_is_added_as_a_full_path(
    journal: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = merged(tmp_path)
    monkeypatch.chdir(tmp_path)

    code, out, _err = run(capsys, "add", model.name)

    assert code == 0
    assert load_journal(journal).entries[0].outputs[0].path == model


def test_an_added_entry_says_so_in_the_list_and_the_detail(
    journal: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model = merged(tmp_path)
    os.utime(model, (1_765_000_000, 1_765_000_000))
    run(capsys, "add", str(model))
    added = load_journal(journal).entries[0]

    _code, listed, _err = run(capsys, "list")
    _code, shown, _err = run(capsys, "show", added.id[:8])

    assert "added" in listed.splitlines()[-1]
    assert "Added to the History from the file" in shown
    assert "no command ran" in shown


def test_add_needs_at_least_one_file(journal: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["history", "add"]) == 2


def test_a_library_that_cannot_be_read_is_said_safely(
    journal: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anima_merger import cli_history
    from anima_merger.core.errors import AnimaMergerError

    def broken(_path: Path) -> object:
        raise AnimaMergerError("bad\x1b[31m index")

    monkeypatch.setattr(cli_history, "load_index", broken)
    model = merged(tmp_path)

    code, _out, err = run(capsys, "add", str(model))

    assert code == 0
    assert "LoRA Library could not be read" in err
    assert "\x1b" not in err
