"""The choices of the Convert page that a file cannot take: one line, the reasons on request
(M4.10g2, idea 2). The full list was long and always open, even when the chosen operation was
valid; what blocks Start stays in the list above the buttons."""

from pathlib import Path

import pytest

from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.modes import UiMode

from .convert_helpers import convert_page_of, fill, make_files, settle


@pytest.fixture
def page(window: MainWindow) -> ConvertPage:
    return convert_page_of(window)


def reason_lines(page: ConvertPage) -> list[str]:
    return [line for line in page.fields.reasons_label.text().splitlines() if line.startswith("- ")]


def test_a_new_page_has_no_line_and_no_button(page: ConvertPage) -> None:
    settle(page)
    fields = page.fields

    assert not fields.unavailable_label.isVisibleTo(page)
    assert not fields.reasons_button.isVisibleTo(page)
    assert not fields.reasons_label.isVisibleTo(page)


def test_a_checkpoint_says_how_many_choices_are_off_and_keeps_the_reasons_closed(
    page: ConvertPage, tmp_path: Path
) -> None:
    files = make_files(tmp_path / "models")
    fill(page, files["ckpt"], tmp_path / "out.safetensors")
    fields = page.fields
    count = len(reason_lines(page))

    assert count >= 2
    assert fields.unavailable_label.text() == f"{count} choices are not available for this file."
    assert fields.unavailable_label.isVisibleTo(page)
    assert fields.reasons_button.isVisibleTo(page)
    assert fields.reasons_button.text() == "Show why"
    assert not fields.reasons_label.isVisibleTo(page)


def test_show_why_opens_the_reasons_and_hide_closes_them(page: ConvertPage, tmp_path: Path) -> None:
    files = make_files(tmp_path / "models")
    fill(page, files["ckpt"], tmp_path / "out.safetensors")
    fields = page.fields

    fields.reasons_button.click()

    assert fields.reasons_label.isVisibleTo(page)
    assert "Merge page" in fields.reasons_label.text()
    assert fields.reasons_button.text() == "Hide"

    fields.reasons_button.click()

    assert not fields.reasons_label.isVisibleTo(page)
    assert fields.reasons_button.text() == "Show why"


def test_the_reasons_stay_open_for_the_next_file(page: ConvertPage, tmp_path: Path) -> None:
    files = make_files(tmp_path / "models")
    fill(page, files["ckpt"], tmp_path / "out.safetensors")
    page.fields.reasons_button.click()

    fill(page, files["kohya"], tmp_path / "out.safetensors")

    assert page.fields.reasons_label.isVisibleTo(page)


def test_the_button_does_nothing_while_no_choice_is_off(page: ConvertPage) -> None:
    settle(page)

    page.fields.reasons_button.click()

    assert not page.fields.unavailable_label.isVisibleTo(page)
    assert not page.fields.reasons_label.isVisibleTo(page)


def test_the_line_goes_when_the_file_goes_and_the_button_keeps_its_state(
    page: ConvertPage, tmp_path: Path
) -> None:
    files = make_files(tmp_path / "models")
    fill(page, files["ckpt"], tmp_path / "out.safetensors")
    page.fields.reasons_button.click()

    page.fields.file.set_path("")
    settle(page)

    assert not page.fields.unavailable_label.isVisibleTo(page)
    assert not page.fields.reasons_label.isVisibleTo(page)
    assert page.fields.reasons_button.isChecked()


@pytest.mark.parametrize("opened", [True, False])
def test_switching_the_mode_keeps_the_line_and_the_list_as_they_were(
    window: MainWindow, page: ConvertPage, tmp_path: Path, opened: bool
) -> None:
    files = make_files(tmp_path / "models")
    fill(page, files["ckpt"], tmp_path / "out.safetensors")
    if opened:
        page.fields.reasons_button.click()
    modes = window.modes
    first = modes.mode()

    for mode in (UiMode.ADVANCED if first is UiMode.SIMPLE else UiMode.SIMPLE, first):
        modes.set_mode(mode)
        assert page.fields.unavailable_label.isVisibleTo(page)
        assert page.fields.reasons_label.isVisibleTo(page) is opened
