"""The LoRA Library page: folders from Settings, the scan in the Queue, the table, the detail and
your data, written to library.json and read back."""

import json
import shutil
from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from anima_merger.library.index_file import load_index
from anima_merger.runtime.settings import Settings, load_settings, save_settings

from .conftest import MakeWindow
from .library_helpers import (
    cell,
    index_file,
    library_page,
    loras,
    names,
    run_library,
    scanned_window,
    select,
    settings_page,
    wait_idle,
)


def test_without_folders_the_page_says_how_to_start(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(run_library)
    window.show()
    page = library_page(window)
    wait_idle(qtbot, page)

    assert "no folders" in page.status_label.text()
    assert not page.scan_button.isEnabled() and page.table.rowCount() == 0
    assert not page.waiting_box.isVisible()
    page.folders_button.click()
    assert window.stack.currentWidget() is settings_page(window)


def test_the_first_folder_starts_the_first_scan(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    lib = loras(tmp_path)
    window = make_window(run_library)
    window.show()
    page = library_page(window)
    wait_idle(qtbot, page)
    settings = settings_page(window)
    settings.library_box._choose_folder = lambda: str(lib)

    settings.library_box.add_button.click()
    qtbot.waitUntil(page.is_scanning, timeout=10_000)
    wait_idle(qtbot, page)

    assert load_settings(settings_path).library_dirs == (lib,)
    assert names(page) == ["acl", "ink"]
    assert "2 trainings, 3 files" in page.status_label.text()
    assert "Last scan" in page.status_label.text()
    assert "scan is done" in page.message_label.text()
    assert settings.library_box.folder_list.count() == 1


def test_a_second_folder_does_not_scan_by_itself_but_says_so(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    other = tmp_path / "other"
    other.mkdir()
    settings = settings_page(window)
    settings.library_box._choose_folder = lambda: str(other)

    settings.library_box.add_button.click()
    wait_idle(qtbot, page)

    assert not page.is_scanning()
    assert "folders changed" in page.status_label.text()
    settings.library_box.folder_list.setCurrentRow(1)
    settings.library_box.remove_button.click()
    wait_idle(qtbot, page)
    assert load_settings(settings_path).library_dirs == (lib,)


def test_the_filters_and_the_detail_of_a_training(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)

    page.filter_bar.search_edit.setText("ink")
    assert names(page) == ["ink"]
    page.filter_bar.search_edit.clear()
    page.filter_bar.blocks_combo.setCurrentIndex(page.filter_bar.blocks_combo.findData(40))
    assert names(page) == []
    page.filter_bar.blocks_combo.setCurrentIndex(0)

    select(page, "acl")
    detail = page.detail
    assert detail.epochs_table.rowCount() == 2
    shown = detail.selected_path()
    assert shown is not None and shown.name == "acl.safetensors"
    general = {
        cell(detail.general_table, row, 0): cell(detail.general_table, row, 1)
        for row in range(detail.general_table.rowCount())
    }
    assert general["Real name"] == "ACL" and general["Format"] == "kohya"
    assert detail.training_table.rowCount() > 0 and detail.tags_table.rowCount() > 0
    assert page.user_box.isEnabled() and page.user_box.triggers_edit.text() == "acl"


def test_your_data_are_saved_and_shown_in_the_table(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    box = page.user_box
    box.type_combo.setCurrentIndex(box.type_combo.findData("character"))
    box.proposed_check.setChecked(False)
    box.triggers_edit.setText("acl, alice")
    box.tags_edit.setText("red")
    box.note_edit.setPlainText("best one")
    assert box.is_dirty() and box.state_label.text() == "Not saved"

    box.save_button.click()
    wait_idle(qtbot, page)

    assert not box.is_dirty() and page.message_label.text() == "Saved."
    row = names(page).index("acl")
    assert cell(page.table, row, 1) == "Character"
    assert cell(page.table, row, 4) == "acl, alice"
    (record,) = load_index(index_file(tmp_path)).runs
    assert record.data.note == "best one" and record.data.tags == ("red",)


def test_data_on_one_file_and_the_chosen_epoch(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.detail.epochs_table.selectRow(0)
    first = page.detail.selected_path()
    assert first is not None and first.name == "acl-000001.safetensors"

    page.user_box.only_file_check.setChecked(True)
    page.user_box.note_edit.setPlainText("first epoch")
    page.user_box.save_button.click()
    wait_idle(qtbot, page)
    page.detail.choose_button.click()
    wait_idle(qtbot, page)

    index = load_index(index_file(tmp_path))
    assert index.file_data[0].path == first and index.file_data[0].data.note == "first epoch"
    assert index.runs[0].chosen == first.name
    assert page.detail.selected_path() == first
    assert "chosen" in cell(page.detail.epochs_table, 0, 3)
    page.detail.last_button.click()
    wait_idle(qtbot, page)
    assert load_index(index_file(tmp_path)).runs == ()


def test_unsaved_changes_are_kept_when_the_user_says_so(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    page.confirm = refuse
    select(page, "acl")
    page.user_box.note_edit.setPlainText("typing")

    select(page, "ink")

    assert asked and "not saved" in asked[0]
    run = page.selected_run()
    assert run is not None and run.name == "acl"
    assert page.user_box.note_edit.toPlainText() == "typing"


def test_waiting_data_are_shown_and_forgotten(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "ink")
    page.user_box.note_edit.setPlainText("keep me")
    page.user_box.save_button.click()
    wait_idle(qtbot, page)
    shutil.rmtree(lib / "ink")
    page.scan()
    wait_idle(qtbot, page)

    assert page.waiting_box.isVisible() and page.waiting_box.entry_list.count() == 1
    assert "keep me" in page.waiting_box.entry_list.item(0).text()
    answers = iter([False, True])
    page.confirm = lambda text: next(answers)
    page.waiting_box.forget_all_button.click()
    assert load_index(index_file(tmp_path)).runs != ()
    page.waiting_box.entry_list.setCurrentRow(0)
    page.waiting_box.forget_button.click()
    wait_idle(qtbot, page)
    assert load_index(index_file(tmp_path)).runs == ()
    assert not page.waiting_box.isVisible()


def test_a_damaged_index_is_said_and_kept(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    lib = loras(tmp_path)
    save_settings(settings_path, Settings(library_dirs=(lib,)))
    index_file(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    index_file(tmp_path).write_text("{nope", encoding="utf-8")
    window = make_window(run_library)
    window.show()
    page = library_page(window)
    wait_idle(qtbot, page)

    assert "could not be read" in page.status_label.text()
    assert index_file(tmp_path).read_text(encoding="utf-8") == "{nope"
    assert (
        page.error_help.isVisibleTo(page)
        and page.error_help.key() == "errors.error.library-history"
    )

    index_file(tmp_path).unlink()  # renamed away, as the card says: the Library starts again
    page.refresh()
    wait_idle(qtbot, page)
    assert "could not be read" not in page.status_label.text()
    assert not page.error_help.isVisibleTo(page)


def test_a_failed_scan_says_why(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    index_file(tmp_path).write_text(json.dumps({"version": 99}), encoding="utf-8")
    page.scan()
    wait_idle(qtbot, page)
    assert "scan failed" in page.message_label.text() and "newer" in page.message_label.text()


def test_another_epoch_asks_before_it_drops_changes_of_one_file(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.user_box.only_file_check.setChecked(True)
    page.user_box.note_edit.setPlainText("this epoch")
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    page.confirm = refuse
    shown = page.detail.selected_path()

    page.detail.epochs_table.selectRow(0)

    assert asked and "not saved" in asked[0]
    assert page.detail.selected_path() == shown
    assert page.user_box.note_edit.toPlainText() == "this epoch"


def test_changes_for_the_training_stay_when_the_epoch_changes(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.user_box.note_edit.setPlainText("whole training")
    page.confirm = lambda text: pytest.fail(f"asked: {text}")

    page.detail.epochs_table.selectRow(0)

    shown = page.detail.selected_path()
    assert shown is not None and shown.name == "acl-000001.safetensors"
    assert page.user_box.note_edit.toPlainText() == "whole training"
    assert page.user_box.is_dirty()


def test_a_new_read_of_the_library_keeps_what_was_typed(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.user_box.note_edit.setPlainText("typing")

    page.refresh()
    wait_idle(qtbot, page)

    run = page.selected_run()
    assert run is not None and run.name == "acl"
    assert page.user_box.note_edit.toPlainText() == "typing" and page.user_box.is_dirty()


def test_only_this_file_asks_before_it_drops_changes(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.user_box.tags_edit.setText("red")
    answers = iter([False, True])
    page.confirm = lambda text: next(answers)

    page.user_box.only_file_check.setChecked(True)
    assert not page.user_box.only_file_check.isChecked()
    assert page.user_box.tags_edit.text() == "red"
    page.user_box.only_file_check.setChecked(True)
    assert page.user_box.only_file_check.isChecked() and page.user_box.tags_edit.text() == ""


def test_nothing_is_written_while_a_scan_runs(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.user_box.note_edit.setPlainText("later")
    before = index_file(tmp_path).read_bytes()
    page.scanner.job_id = 999  # as if a scan ran

    page.user_box.save_button.click()
    page.detail.choose_button.click()

    assert not page._writer.is_running()
    assert "Wait for the scan" in page.message_label.text()
    assert page.user_box.note_edit.toPlainText() == "later"
    assert index_file(tmp_path).read_bytes() == before
    page.scanner.job_id = None


def test_a_write_that_fails_says_what_to_do(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    page._on_written(OSError(28, "No space left on device"))
    assert "free space" in page.message_label.text()


def test_an_identical_copy_in_another_folder_is_listed_once(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    lib = loras(tmp_path)
    other = tmp_path / "krita"
    shutil.copytree(lib / "ink", other / "ink")
    save_settings(settings_path, Settings(library_dirs=(lib, other)))
    window = make_window(run_library)
    window.show()
    page = library_page(window)
    wait_idle(qtbot, page)
    page.scan()
    wait_idle(qtbot, page)
    opened: list[object] = []

    def open_url(url: object) -> bool:
        opened.append(url)
        return True

    page.detail.open_url = open_url

    assert names(page) == ["acl", "ink [copies in other folders]"]
    assert "identical copy" in page.status_label.text()
    select(page, "ink [copies in other folders]")
    general = page.detail.general_table
    rows = [cell(general, row, 0) for row in range(general.rowCount())]
    copy_row = next(row for row, label in enumerate(rows) if label.startswith("Identical copy"))
    assert cell(general, copy_row, 1).startswith(str(other / "ink"))
    page.detail._open_copy_folder(copy_row, 1)
    assert len(opened) == 1
