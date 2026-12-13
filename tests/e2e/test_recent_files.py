"""The Recent button of the model fields, in the real window, and its box in the Settings."""

from pathlib import Path

import pytest
from PySide6.QtGui import QAction
from pytestqt.qtbot import QtBot

from anima_merger.runtime.recent_files import load_recent, recent_files_path, remember_file
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.file_list import FileList
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.recent_files import RecentButton, RecentFilesBox
from tests.synthetic import write_checkpoint, write_lora

from .helpers import wait_until


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    return (
        write_checkpoint(tmp_path / "base.safetensors", blocks=28),
        write_lora(tmp_path / "style.safetensors", blocks=28),
    )


def make_picker(qtbot: QtBot, settings_path: Path, expect: str = "any") -> ModelPicker:
    widget = ModelPicker("Model", expect, settings_path=settings_path)  # type: ignore[arg-type]
    qtbot.addWidget(widget)
    widget.show()
    return widget


def button_of(widget: ModelPicker | FileList) -> RecentButton:
    assert widget.recent_button is not None
    return widget.recent_button


def opened(button: RecentButton) -> list[QAction]:
    """The lines of the menu once the files have been looked for."""
    button.files_menu.aboutToShow.emit()
    wait_until(lambda: not button.is_checking())
    return [action for action in button.files_menu.actions() if not action.isSeparator()]


def choose(widget: ModelPicker, path: Path) -> None:
    widget.picker.choose(str(path))  # what Browse does
    wait_until(lambda: not widget.is_reading())


def test_a_file_chosen_in_one_field_is_offered_by_another(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    first, second = (make_picker(qtbot, settings_path) for _ in range(2))
    choose(first, files[0])

    lines = opened(button_of(second))
    assert lines[1].text().startswith("base.safetensors (in ")
    assert lines[1].toolTip() == str(files[0])
    lines[1].trigger()
    wait_until(lambda: second.block_count() == 28)

    assert second.path() == str(files[0])


def test_a_typed_file_is_remembered_and_a_wrong_one_is_not(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    picker = make_picker(qtbot, settings_path, "lora")
    for path in (files[0], files[0].with_name("gone.safetensors"), files[1]):
        picker.picker.edit.setText(str(path))
        picker.picker.edit.editingFinished.emit()
        wait_until(lambda: not picker.is_reading())

    found = load_recent(recent_files_path(settings_path))

    assert found.checkpoints == () and found.loras == (files[1],)


def test_a_file_put_by_the_app_is_not_remembered_even_when_the_field_is_left(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    picker = make_picker(qtbot, settings_path)
    picker.set_path(str(files[0]))
    picker.picker.edit.editingFinished.emit()
    wait_until(lambda: not picker.is_reading())
    picker.picker.edit.editingFinished.emit()

    assert not recent_files_path(settings_path).exists()


def test_choosing_on_purpose_the_file_the_app_had_put_remembers_it(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    picker = make_picker(qtbot, settings_path)
    picker.set_path(str(files[0]))
    wait_until(lambda: not picker.is_reading())

    choose(picker, files[0])

    assert load_recent(recent_files_path(settings_path)).checkpoints == (files[0],)


def test_a_choice_replaced_by_the_app_before_it_is_read_is_not_remembered(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    picker = make_picker(qtbot, settings_path)
    picker.picker.choose(str(files[0]))
    picker.set_path(str(files[1]))
    wait_until(lambda: not picker.is_reading())

    assert not recent_files_path(settings_path).exists()


def test_a_file_that_is_gone_is_off_with_the_reason(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    picker = make_picker(qtbot, settings_path, "lora")
    choose(picker, files[1])
    files[1].unlink()

    line = opened(button_of(picker))[0]

    assert not line.isEnabled() and "not there now" in line.text()
    assert "moved, renamed or deleted" in line.toolTip()


def test_an_empty_list_says_so_and_clear_empties_it(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    picker = make_picker(qtbot, settings_path)
    assert [line.text() for line in opened(button_of(picker))] == ["No recent file yet"]
    choose(picker, files[0])

    opened(button_of(picker))[-1].trigger()

    assert [line.text() for line in opened(button_of(picker))] == ["No recent file yet"]
    assert files[0].exists() and picker.path() == str(files[0])


def test_a_damaged_list_stops_nothing_and_is_told_in_the_menu(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    path = recent_files_path(settings_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not json", encoding="utf-8")
    picker = make_picker(qtbot, settings_path)

    choose(picker, files[0])

    assert picker.block_count() == 28
    line, clear = opened(button_of(picker))
    assert "could not be read" in line.text() and "not valid" in line.toolTip()
    assert path.read_text(encoding="utf-8") == "not json"
    clear.trigger()
    assert [text.text() for text in opened(button_of(picker))] == ["No recent file yet"]


def test_a_failure_to_save_is_told_the_next_time_the_menu_opens(
    qtbot: QtBot, settings_path: Path, files: tuple[Path, Path]
) -> None:
    picker = make_picker(qtbot, settings_path, "checkpoint")
    button_of(picker).remember("checkpoint", Path("/m/a‮.safetensors"))

    line = opened(button_of(picker))[0]
    assert "could not be read or saved" in line.text() and "cannot be kept" in line.toolTip()

    choose(picker, files[0])
    assert opened(button_of(picker))[0].isEnabled()


def test_every_model_field_of_the_window_has_the_button(window: MainWindow) -> None:
    pickers = window.findChildren(ModelPicker)
    lists = window.findChildren(FileList)

    assert len(pickers) > 10 and len(lists) == 4
    assert all(picker.recent_button is not None for picker in pickers)
    assert all(files.recent_button is not None for files in lists)


def test_a_list_of_checkpoints_takes_a_recent_one(
    window: MainWindow, settings_path: Path, files: tuple[Path, Path]
) -> None:
    remember_file(recent_files_path(settings_path), "checkpoint", files[0])
    models = window.findChildren(FileList)[0]

    opened(button_of(models))[0].trigger()

    assert models.paths() == (str(files[0]),)


def test_the_settings_empty_the_list(window: MainWindow, settings_path: Path) -> None:
    path = recent_files_path(settings_path)
    remember_file(path, "lora", Path("/l/a.safetensors"))
    box = window.findChildren(RecentFilesBox)[0]

    box.clear_button.click()

    assert load_recent(path).loras == () and "No file was deleted" in box.message_label.text()


def test_the_settings_tell_why_the_list_cannot_be_emptied(
    window: MainWindow, settings_path: Path
) -> None:
    recent_files_path(settings_path).mkdir(parents=True)
    box = window.findChildren(RecentFilesBox)[0]

    box.clear_button.click()

    assert "folder" in box.message_label.text()
