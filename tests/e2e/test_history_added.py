"""The History page with files added by the user: Add files..., the Origin filter, the mark in the
list, and Use in the Preview, which fills the Preview page with the settings of a picture."""

import json
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.history.journal import HistoryJournalError, load_journal
from anima_merger.ui.history_page import HistoryPage
from anima_merger.ui.preview_page import PreviewPage
from tests.st_files import write_safetensors
from tests.unit.picture_helpers import merger_texts, write_png
from tests.unit.recipe_helpers import recipe_data
from tests.unit.test_png_settings import _png_with_text

from .conftest import MakeWindow
from .preview_helpers import preview_page_of
from .test_history_page import cell, journal, opened_page, select_rows, shown_ids, wait_idle


def merged(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return write_safetensors(
        folder / "merged.safetensors",
        {"w": ("F32", (1,))},
        metadata={RECIPE_KEY: json.dumps(recipe_data())},
    )


def add(qtbot: QtBot, page: HistoryPage, *paths: Path) -> None:
    page.choose_files = lambda: list(paths)
    page.add_button.click()
    wait_idle(qtbot, page)


def test_files_added_are_listed_marked_and_said(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    page = opened_page(make_window, qtbot)
    model = merged(tmp_path / "old")

    add(qtbot, page, model)

    assert len(shown_ids(page)) == 1
    assert cell(page, 0, 3) == "added"
    assert page.message_label.text() == "1 file was added to the History."
    assert load_journal(journal(tmp_path)).entries[0].origin == "added"

    add(qtbot, page, model)

    assert page.message_label.text() == "1 file was in the History already."


def test_a_refused_file_is_said_as_an_error(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    page = opened_page(make_window, qtbot)
    plain = write_safetensors(tmp_path / "plain.safetensors", {"w": ("F32", (1,))})

    add(qtbot, page, plain)

    assert "Not added" in page.message_label.text()
    assert "no recipe" in page.message_label.text()
    assert page.message_label.styleSheet() != ""


def test_choosing_nothing_adds_nothing(make_window: MakeWindow, qtbot: QtBot) -> None:
    page = opened_page(make_window, qtbot)

    add(qtbot, page)

    assert shown_ids(page) == []
    assert page.add_button.isEnabled()


def test_the_origin_filter_keeps_the_entries_added(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    from anima_merger.history.journal import append_entry
    from tests.unit.history_helpers import entry

    append_entry(journal(tmp_path), entry(1))
    page = opened_page(make_window, qtbot)
    add(qtbot, page, merged(tmp_path / "old"))
    assert len(shown_ids(page)) == 2

    combo = page.filter_bar.origin_combo
    combo.setCurrentIndex(combo.findData("added"))

    assert [cell(page, row, 3) for row in range(page.table.rowCount())] == ["added"]


def test_the_detail_of_an_added_entry_has_nothing_to_copy(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    page = opened_page(make_window, qtbot)
    add(qtbot, page, merged(tmp_path / "old"))

    select_rows(qtbot, page, 0)

    assert "no command ran" in page.detail.text_label.text()
    assert not page.detail.copy_button.isEnabled()
    assert "added from a file" in page.detail.copy_button.toolTip()
    assert page.detail.load_button.isEnabled()  # its recipe loads into the Merge page
    assert not page.detail.picture_button.isEnabled()  # no picture


# -- Use in the Preview ----------------------------------------------------------------------


def picture_with_lora(tmp_path: Path) -> tuple[Path, Path]:
    """A picture of this app that names `acl.safetensors`, which sits beside it."""
    folder = tmp_path / "pics"
    folder.mkdir()
    lora = write_safetensors(folder / "acl.safetensors", {"w": ("F32", (1,))})
    picture = write_png(folder / "cat.png", merger_texts({"acl.safetensors": None}, prompt="a cat"))
    return picture, lora


def use_picture(qtbot: QtBot, page: HistoryPage) -> PreviewPage:
    select_rows(qtbot, page, 0)
    assert page.detail.picture_button.isEnabled()
    page.detail.picture_button.click()
    window = page.window()
    preview = window.stack.currentWidget()  # type: ignore[attr-defined]
    assert isinstance(preview, PreviewPage)
    qtbot.waitUntil(lambda: not preview.is_reading_picture(), timeout=10_000)
    return preview


def test_a_picture_fills_the_preview_page(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    picture, lora = picture_with_lora(tmp_path)
    page = opened_page(make_window, qtbot)
    add(qtbot, page, picture)

    preview = use_picture(qtbot, page)

    form = preview.fields.current_form()
    assert form.prompt == "a cat"
    assert [row.path for row in form.loras] == [str(lora)]
    assert form.seed == "42"
    note = preview.fields.picture_label.text()
    assert "Filled from the picture cat.png, made by this app" in note
    assert "anima.safetensors" in note  # the checkpoint is nowhere: named, its field empty
    assert form.checkpoint == ""


def test_a_written_prompt_is_asked_about_and_kept_when_refused(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    picture, _lora = picture_with_lora(tmp_path)
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    window = make_window(confirm_replace=refuse)
    window.show()
    preview_page_of(window).fields.prompt_edit.setPlainText("my own words")
    window.show_page("history")
    page = window.stack.currentWidget()
    assert isinstance(page, HistoryPage)
    wait_idle(qtbot, page)
    add(qtbot, page, picture)

    preview = use_picture(qtbot, page)

    assert len(asked) == 1 and "the prompts or templates you wrote" in asked[0]
    assert preview.fields.current_form().prompt == "my own words"
    assert "Nothing was changed" in preview.result_label.text()


def test_a_picture_gone_since_says_why(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    picture = tmp_path / "pics" / "cat.png"
    picture.parent.mkdir()
    picture.write_bytes(_png_with_text("parameters", "x\nSteps: 9"))
    page = opened_page(make_window, qtbot)
    add(qtbot, page, picture)
    select_rows(qtbot, page, 0)
    picture.unlink()

    # the detail was read while the picture was there: the button is on, the reading fails
    preview = use_picture_without_check(qtbot, page)

    assert "The picture could not be used" in preview.result_label.text()
    assert "cat.png" in preview.result_label.text()


def use_picture_without_check(qtbot: QtBot, page: HistoryPage) -> PreviewPage:
    page.detail.picture_button.click()
    preview = page.window().stack.currentWidget()  # type: ignore[attr-defined]
    assert isinstance(preview, PreviewPage)
    qtbot.waitUntil(lambda: not preview.is_reading_picture(), timeout=10_000)
    return preview


def test_a_picture_waits_while_a_preview_runs(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picture, _lora = picture_with_lora(tmp_path)
    page = opened_page(make_window, qtbot)
    add(qtbot, page, picture)
    window = page.window()
    preview = preview_page_of(window)  # type: ignore[arg-type]
    preview.fields.prompt_edit.setPlainText("the running job's words")
    monkeypatch.setattr(preview.tracker, "is_busy", lambda: True)
    window.show_page("history")  # type: ignore[attr-defined]
    select_rows(qtbot, page, 0)

    page.detail.picture_button.click()

    assert window.stack.currentWidget() is page  # type: ignore[attr-defined]
    assert "A preview is running" in page.message_label.text()
    assert not preview.is_reading_picture()
    assert preview.fields.current_form().prompt == "the running job's words"


def test_a_preview_started_during_the_reading_keeps_its_form(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picture, _lora = picture_with_lora(tmp_path)
    window = make_window()
    preview = preview_page_of(window)
    preview.fields.prompt_edit.setPlainText("the running job's words")
    preview.result_label.setText("Making the picture...")

    window.picture_in_preview(picture)
    monkeypatch.setattr(preview.tracker, "is_busy", lambda: True)
    qtbot.waitUntil(lambda: not preview.is_reading_picture(), timeout=10_000)

    assert preview.fields.current_form().prompt == "the running job's words"
    assert preview.result_label.text() == "Making the picture..."
    assert "A preview started" in preview.fields.picture_label.text()


def test_a_picture_that_breaks_the_reading_says_it_plainly(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    picture, _lora = picture_with_lora(tmp_path)

    def broken(*_args: object) -> object:
        raise ValueError("odd chunk")

    monkeypatch.setattr("anima_merger.ui.preview_page.read_picture", broken)
    window = make_window()
    preview = preview_page_of(window)

    window.picture_in_preview(picture)
    qtbot.waitUntil(lambda: not preview.is_reading_picture(), timeout=10_000)

    text = preview.result_label.text()
    assert "may be damaged" in text
    assert "odd chunk" not in text  # the inner words of an unexpected failure stay out


def test_a_journal_failure_says_some_files_may_be_added(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_args: object) -> object:
        raise HistoryJournalError("disk full")

    monkeypatch.setattr("anima_merger.ui.history_page.add_to_history", failing)
    page = opened_page(make_window, qtbot)

    add(qtbot, page, merged(tmp_path / "out"))

    text = page.message_label.text()
    assert "disk full" in text
    assert "chosen before the problem may have been added" in text
