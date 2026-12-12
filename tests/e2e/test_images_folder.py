"""The folder of the images is in plain sight, in the Preview and in the Settings."""

import json
import threading
from pathlib import Path

import pytest
from PySide6.QtCore import Qt, QUrl
from PySide6.QtTest import QTest
from pytestqt.qtbot import QtBot

from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.ui.settings_page import SettingsPage
from anima_merger.viewmodel.images_folder import FolderState

from .conftest import MakeWindow
from .helpers import wait_until
from .preview_helpers import preview_page_of, settle


def choose(settings_path: Path, folder: Path) -> None:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps({"version": 1, "images_dir": str(folder)}))


def shown_preview(window: MainWindow) -> PreviewPage:
    window.show()
    page = preview_page_of(window)
    settle(page)
    wait_until(lambda: not page.images_bar.is_reading())
    return page


def shown_settings(window: MainWindow) -> SettingsPage:
    window.show()
    window.show_page("settings")
    page = window.settings_page
    wait_until(lambda: not page.images_box.is_reading())
    return page


def test_the_preview_says_where_the_images_go_in_every_mode(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    choose(settings_path, tmp_path / "pics")
    page = shown_preview(make_window())

    for mode in ("grid", "blocks", "explore", "image"):
        page.set_mode(mode)
        assert page.images_bar.isVisible()
        assert str(tmp_path / "pics") in page.images_bar.label.text()


def test_the_folder_of_the_file_chosen_by_hand_is_shown_in_the_image_mode_only(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    choose(settings_path, tmp_path / "pics")
    window = make_window()
    window.advanced_check.setChecked(True)
    page = shown_preview(window)
    page.fields.output.set_path(str(tmp_path / "mine" / "a.png"))
    settle(page)

    assert str(tmp_path / "mine") in page.images_bar.label.text()
    page.set_mode("grid")
    assert str(tmp_path / "pics") in page.images_bar.label.text()


def test_the_folder_opens_once_it_is_there(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "pics"
    choose(settings_path, folder)
    window = make_window()
    page = shown_preview(window)
    opened: list[QUrl] = []
    page._open_url = opened.append
    assert not page.images_bar.open_button.isEnabled()
    assert "first image" in page.images_bar.open_button.toolTip()

    folder.mkdir()
    page.images_bar.refresh()
    wait_until(lambda: page.images_bar.open_button.isEnabled())
    page.images_bar.open_button.click()

    assert opened == [QUrl.fromLocalFile(str(folder))]


def test_change_goes_to_the_settings_and_the_new_folder_is_shown_coming_back(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    choose(settings_path, tmp_path / "pics")
    window = make_window()
    page = shown_preview(window)

    page.images_bar.change_button.click()

    assert window.stack.currentWidget() is window.settings_page
    window.settings_page.images_dir_picker.set_path(str(tmp_path / "other"))
    window.settings_page.save_button.click()
    page = shown_preview(window)
    wait_until(lambda: str(tmp_path / "other") in page.images_bar.label.text())


def test_the_settings_show_the_folder_in_use_and_its_space(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "pics"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"x" * 1500)
    choose(settings_path, folder)
    page = shown_settings(make_window())

    assert str(folder) in page.images_box.in_use_label.text()
    assert "1 file" in page.images_box.usage_label.text()
    assert "1.5 KB" in page.images_box.usage_label.text()
    assert page.images_box.open_button.isEnabled()


def test_the_images_left_in_the_old_folder_are_said_and_can_be_opened(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "home" / "Pictures").mkdir()
    old = tmp_path / "datadir" / "generated"
    old.mkdir(parents=True)
    (tmp_path / "datadir").chmod(0o700)
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR")  # it would keep the images in the data folder
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps({"version": 1, "data_dir": str(tmp_path / "datadir")}))
    (old / "a.png").write_bytes(b"x")
    page = shown_settings(make_window())
    opened: list[QUrl] = []
    page.images_box._open_url = opened.append

    assert "Pictures" in page.images_box.in_use_label.text()
    assert str(old) in page.images_box.old_label.text()
    assert "before" in page.images_box.old_button.toolTip()
    page.images_box.old_button.click()
    assert opened == [QUrl.fromLocalFile(str(old))]


def test_a_cache_folder_is_warned_about_while_it_is_chosen_and_can_still_be_saved(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page = shown_settings(make_window())
    risky = tmp_path / ".cache" / "pics"

    page.images_dir_picker.edit.setText(str(risky))

    assert ".cache" in page.images_box.risk_label.text()
    page.save_button.click()
    assert json.loads(settings_path.read_text())["images_dir"] == str(risky)
    wait_until(lambda: str(risky) in page.images_box.in_use_label.text())
    preview = shown_preview_of(page)
    assert "hidden" in preview.images_bar.risk_label.text()


def shown_preview_of(page: SettingsPage) -> PreviewPage:
    window = page.window()
    assert isinstance(window, MainWindow)
    return shown_preview(window)


def test_a_settings_file_that_cannot_be_read_is_said_in_the_preview(
    make_window: MakeWindow, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text("not json")
    page = shown_preview(make_window())

    assert "not valid JSON" in page.images_bar.label.text()
    assert not page.images_bar.open_button.isEnabled()


def test_clearing_the_field_takes_the_warning_of_the_old_choice_away(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    risky = tmp_path / ".cache" / "pics"
    choose(settings_path, risky)
    page = shown_settings(make_window())
    wait_until(lambda: str(risky) in page.images_box.risk_label.text())

    page.images_dir_picker.edit.setText("")
    wait_until(lambda: not page.images_box.is_reading())

    assert str(risky) not in page.images_box.risk_label.text()


def test_a_file_in_a_folder_that_is_not_there_has_no_folder_to_open(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    choose(settings_path, tmp_path / "pics")
    window = make_window()
    window.advanced_check.setChecked(True)
    page = shown_preview(window)

    page.fields.output.set_path(str(tmp_path / "nope" / "a.png"))
    settle(page)
    wait_until(lambda: not page.images_bar.is_reading())
    assert not page.images_bar.open_button.isEnabled()
    assert "not there" in page.images_bar.open_button.toolTip()
    (tmp_path / "nope").mkdir()
    page.images_bar.refresh()

    wait_until(lambda: page.images_bar.open_button.isEnabled())


def test_a_folder_that_does_not_open_is_said(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "pics"
    folder.mkdir()
    choose(settings_path, folder)
    window = make_window()
    preview = shown_preview(window)
    preview._open_url = lambda _url: False
    wait_until(lambda: preview.images_bar.open_button.isEnabled())

    preview.images_bar.open_button.click()

    assert "could not be opened" in preview.images_bar.problem_label.text()
    page = shown_settings(window)
    page.images_box._open_url = lambda _url: False
    page.images_box.open_button.click()
    assert "could not be opened" in page.images_box.problem_label.text()
    page.images_box.refresh()
    preview.images_bar.refresh()
    wait_until(lambda: not page.images_box.is_reading() and not preview.images_bar.is_reading())
    assert page.images_box.problem_label.isHidden() and preview.images_bar.problem_label.isHidden()


def test_the_window_does_not_wait_for_a_disk_that_does_not_answer(
    make_window: MakeWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    page = shown_settings(make_window())
    asked = threading.Event()
    answer = threading.Event()

    def stuck(*_: object) -> FolderState:
        asked.set()
        answer.wait(5)
        return FolderState(exists=False, risk=None)

    monkeypatch.setattr("anima_merger.ui.widgets.images_folder.read_folder_state", stuck)
    page.images_dir_picker.edit.setText(str(tmp_path / ".cache" / "nas"))

    assert ".cache" in page.images_box.risk_label.text()  # the name alone says it, at once
    wait_until(asked.is_set)
    assert page.images_box.is_reading()
    answer.set()
    wait_until(lambda: not page.images_box.is_reading())


def test_a_folder_that_is_not_saved_is_said_in_the_settings_and_in_the_preview(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    choose(settings_path, tmp_path / "pics")
    window = make_window()
    page = shown_settings(window)
    box = page.images_box
    assert box.pending_label.isHidden()

    page.images_dir_picker.edit.setText(str(tmp_path / "other"))

    assert "Not saved yet" in box.pending_label.text() and not box.pending_label.isHidden()
    assert str(tmp_path / "pics") in box.pending_label.text()
    bar = preview_page_of(window).images_bar
    assert str(tmp_path / "other") in bar.pending_label.text() and not bar.pending_label.isHidden()
    page.save_button.click()
    assert box.pending_label.isHidden() and bar.pending_label.isHidden()

    page.images_dir_picker.edit.setText("")
    assert not box.pending_label.isHidden() and not bar.pending_label.isHidden()
    page.reload_button.click()
    assert box.pending_label.isHidden() and bar.pending_label.isHidden()


def test_a_folder_chosen_with_browse_is_saved_at_once_and_alone(
    make_window: MakeWindow,
    settings_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    page = shown_settings(make_window())
    page.data_dir_picker.edit.setText(str(tmp_path / "typed-and-not-saved"))
    folder = tmp_path / "mine"
    folder.mkdir()
    monkeypatch.setattr(
        "anima_merger.ui.widgets.path_picker.QFileDialog.getExistingDirectory",
        lambda *_: str(folder),
    )

    page.images_dir_picker.browse_button.click()

    saved = json.loads(settings_path.read_text())
    assert saved["images_dir"] == str(folder) and saved["data_dir"] is None
    assert page.data_dir_picker.path() == str(tmp_path / "typed-and-not-saved")
    assert page.images_box.pending_label.isHidden()
    assert "saved" in page.message_label.text().lower()
    wait_until(lambda: str(folder) in page.images_box.in_use_label.text())


def test_enter_in_the_field_saves_the_folder(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    page = shown_settings(make_window())
    page.images_dir_picker.edit.setText(str(tmp_path / "mine"))

    QTest.keyClick(page.images_dir_picker.edit, Qt.Key.Key_Return)

    assert json.loads(settings_path.read_text())["images_dir"] == str(tmp_path / "mine")
    assert "first image" in page.message_label.text()


def test_a_folder_that_cannot_be_made_is_not_saved(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    choose(settings_path, tmp_path / "pics")
    (tmp_path / "file").write_bytes(b"x")
    page = shown_settings(make_window())
    page.images_dir_picker.edit.setText(str(tmp_path / "file" / "x"))

    page.save_button.click()
    assert "cannot be made" in page.message_label.text()
    QTest.keyClick(page.images_dir_picker.edit, Qt.Key.Key_Return)

    assert "cannot be made" in page.message_label.text()
    assert json.loads(settings_path.read_text())["images_dir"] == str(tmp_path / "pics")
    text = page.images_box.pending_label.text()
    assert "cannot be used" in text and "press Save" not in text
    page.images_dir_picker.edit.setText(str(tmp_path / "good"))
    assert "press Save" in page.images_box.pending_label.text()


def test_the_path_saved_with_enter_is_shown_as_it_was_saved(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    page = shown_settings(make_window())
    page.images_dir_picker.edit.setText(str(tmp_path / "a" / ".." / "mine"))

    QTest.keyClick(page.images_dir_picker.edit, Qt.Key.Key_Return)

    assert page.images_dir_picker.path() == str(tmp_path / "mine")
    assert page.images_box.pending_label.isHidden()


def test_the_folder_in_use_is_shown_before_its_files_are_counted(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    answer = threading.Event()
    monkeypatch.setattr(
        "anima_merger.ui.widgets.images_folder.read_space", lambda _place: answer.wait(10) and None
    )
    choose(settings_path, tmp_path / "pics")
    window = make_window()
    window.show()
    window.show_page("settings")
    page = window.settings_page

    wait_until(lambda: str(tmp_path / "pics") in page.images_box.in_use_label.text())
    page.images_dir_picker.edit.setText(str(tmp_path / "new"))
    page.save_button.click()

    assert str(tmp_path / "pics") not in page.images_box.in_use_label.text()
    wait_until(lambda: str(tmp_path / "new") in page.images_box.in_use_label.text())
    answer.set()
    wait_until(lambda: not page.images_box.is_reading())


def test_a_folder_still_being_checked_is_not_said_to_be_missing(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> FolderState:
        raise OSError("no answer")

    monkeypatch.setattr("anima_merger.ui.widgets.images_folder.read_folder_state", broken)
    choose(settings_path, tmp_path)
    page = shown_preview(make_window())

    assert "could not be checked" in page.images_bar.open_button.toolTip()
