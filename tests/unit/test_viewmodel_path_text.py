"""A leading `~` in a typed path is the home folder, as in a shell; nothing else changes."""

from pathlib import Path

import pytest

from anima_merger.viewmodel.path_text import browse_start, expand_home, with_filter_ending


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_a_leading_tilde_is_the_home_folder(home: Path) -> None:
    assert expand_home("~/out/a.safetensors") == f"{home}/out/a.safetensors"
    assert expand_home("  ~/out/a.safetensors ") == f"{home}/out/a.safetensors"
    assert expand_home("~") == str(home) and expand_home("~/") == f"{home}/"


@pytest.mark.parametrize(
    "text",
    ["", "  ", "/abs/a.safetensors", "rel/a.safetensors", "~other/a", "a/~/b", "~~/a", "x~/a"],
)
def test_any_other_text_is_left_as_it_is(home: Path, text: str) -> None:
    assert expand_home(text) == text


# -- the ending of a file chosen in a save window ---------------------------------------------


@pytest.mark.parametrize(
    ("chosen", "file_filter", "expected"),
    [
        ("/out/report", "JSON files (*.json)", "/out/report.json"),
        ("/out/table", "CSV tables (*.csv)", "/out/table.csv"),
        ("/out/mix", "Safetensors models (*.safetensors)", "/out/mix.safetensors"),
        ("/out/mix_v1.5", "Safetensors models (*.safetensors)", "/out/mix_v1.5.safetensors"),
        ("/out/report.json", "JSON files (*.json)", "/out/report.json"),
        ("/out/report.JSON", "JSON files (*.json)", "/out/report.JSON"),
        ("/out/report.txt", "JSON files (*.json)", "/out/report.txt"),
        ("/out/report", "", "/out/report"),
        ("/out/report", "Any (*)", "/out/report"),
        ("/out/report", "Tables (*.csv *.tsv)", "/out/report"),
        ("", "JSON files (*.json)", ""),
        ("/out/", "JSON files (*.json)", "/out/"),
        ("/out/.", "JSON files (*.json)", "/out/."),
        ("/out/..", "JSON files (*.json)", "/out/.."),
        ("/out/.json", "JSON files (*.json)", "/out/.json"),
        ("/out/.hidden", "JSON files (*.json)", "/out/.hidden"),
    ],
)
def test_a_name_without_an_ending_gets_the_one_of_the_filter(
    chosen: str, file_filter: str, expected: str
) -> None:
    assert with_filter_ending(chosen, file_filter) == expected


def test_the_ending_is_read_from_a_translated_filter() -> None:
    assert with_filter_ending("/out/a", "Modelli safetensors (*.safetensors)") == (
        "/out/a.safetensors"
    )


# -- where Browse opens (M4.10g2, idea 3) ------------------------------------------------------


def test_a_field_with_a_path_opens_there(tmp_path: Path) -> None:
    assert browse_start("/some/out.safetensors", str(tmp_path / "a.safetensors")) == (
        "/some/out.safetensors"
    )


def test_an_empty_field_opens_in_the_folder_of_the_reference_file(tmp_path: Path) -> None:
    model = tmp_path / "models" / "a.safetensors"
    model.parent.mkdir()
    assert browse_start("  ", str(model)) == str(model.parent)


def test_a_reference_in_a_folder_that_is_gone_gives_nothing(tmp_path: Path) -> None:
    assert browse_start("", str(tmp_path / "gone" / "a.safetensors")) == ""


@pytest.mark.parametrize("reference", ["", "   ", "a.safetensors", "models/a.safetensors"])
def test_no_reference_or_a_relative_one_gives_nothing(reference: str) -> None:
    assert browse_start("", reference) == ""


def test_spaces_around_the_paths_do_not_count(tmp_path: Path) -> None:
    assert browse_start("   ", f"  {tmp_path / 'a.safetensors'} ") == str(tmp_path)
    assert browse_start(" /x/out.safetensors ", "") == "/x/out.safetensors"


def test_a_folder_as_input_is_used_as_it_is(tmp_path: Path) -> None:
    assert browse_start("", str(tmp_path)) == str(tmp_path)


def test_an_input_under_a_file_gives_nothing(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert browse_start("", str(blocker / "a.safetensors")) == ""


def test_a_home_folder_input_is_expanded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "models").mkdir()
    assert browse_start("", "~/models/a.safetensors") == str(tmp_path / "models")
