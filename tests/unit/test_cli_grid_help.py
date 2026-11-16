"""The help of `grid` explains the sheet, the queue and the exit codes in plain words."""

import pytest

from anima_merger.cli import main


@pytest.fixture
def text(capsys: pytest.CaptureFixture[str]) -> str:
    assert main(["grid", "--help"]) == 0
    return " ".join(capsys.readouterr().out.split())


def test_the_sheet_is_explained_with_how_to_build_it_again(text: str) -> None:
    assert "sheet.jpg" in text and "sheet_z01.jpg" in text
    assert "512 pixels" in text and "quality 90" in text
    assert "x values go across" in text and "y values down" in text
    assert "grey box" in text and "missing" in text
    assert "not here yet" not in text and "come later" not in text
    assert "builds the sheet again" in text and "without loading" in text
    assert "replaces only a sheet this app made" in text
    assert "Pillow" in text


def test_the_queue_format_limits_and_example_are_in_the_help(text: str) -> None:
    assert "--queue FILE" in text and "one grid per line" in text
    assert "without the words 'anima-merger grid'" in text
    assert "# comments" in text and "Blank lines" in text
    assert "--model /models/anima.safetensors" in text  # the example
    assert "at most 50 grids" in text and "1 MiB" in text
    assert "--check" in text and "--no-hash" in text
    assert "done" in text and "incomplete" in text and "failed" in text
    assert "UTF-8" in text


def test_the_reliability_labels_go_with_the_claims_about_the_sheet_and_the_queue(
    text: str,
) -> None:
    assert text.count("certo") >= 2 and text.count("probabile") >= 3


def test_the_exit_codes_include_the_queue(text: str) -> None:
    assert "130" in text and "the whole queue" in text
    assert "a queue file or a line of it that cannot be used" in text


def test_the_lock_is_explained(text: str) -> None:
    assert "grid.lock" in text and "second run on the same folder" in text and "same folder" in text


def test_the_wrapping_of_a_sheet_with_only_an_x_axis_is_in_the_help(text: str) -> None:
    assert "only an x axis" in text and "wrapped at 4 columns" in text
    assert "own labels" in text


def test_the_scale_axis_and_its_options_are_explained_with_an_example(text: str) -> None:
    assert "scale" in text and "--scale-blocks" in text and "--scale-lora" in text
    assert "--x scale=0,0.5,1 --scale-blocks 12-15 --y strength1=0.8,1" in text
    assert "Only the main blocks" in text
    assert "ONE selection" in text and "counting from 1" in text
    assert "blocks 12-15 x0.5" in text
    assert "da verificare su Anima" in text
    assert "cannot be used with a model axis" in text
