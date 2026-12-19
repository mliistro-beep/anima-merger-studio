"""The output folders of the Settings page, and the Output file of the pages that use them."""

from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from anima_merger.runtime.settings import Settings, load_settings, save_settings
from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.output_folders import OutputKind

from .conftest import MakeWindow
from .convert_helpers import convert_page_of, make_files, settle
from .test_browse_start import REFERENCES, output_of, page_of, starts  # noqa: F401 - a fixture

KIND_OF_PAGE = {
    "merge": OutputKind.CHECKPOINT,
    "bake": OutputKind.CHECKPOINT,
    "lora-merge": OutputKind.LORA,
    "lora-resize": OutputKind.LORA,
    "extract": OutputKind.LORA,
    "compat-fix": OutputKind.LORA,
}


@pytest.fixture
def folders(tmp_path: Path, settings_path: Path) -> dict[OutputKind, Path]:
    found = {kind: tmp_path / f"out-{kind.value}" for kind in OutputKind}
    for folder in found.values():
        folder.mkdir()
    save_settings(
        settings_path,
        Settings(
            checkpoint_output_dir=found[OutputKind.CHECKPOINT],
            lora_output_dir=found[OutputKind.LORA],
        ),
    )
    return found


@pytest.mark.parametrize("key", list(KIND_OF_PAGE))
def test_the_output_opens_in_the_folder_of_its_kind_not_beside_the_input(
    window: MainWindow,
    key: str,
    tmp_path: Path,
    folders: dict[OutputKind, Path],
    starts: list[str],  # noqa: F811
) -> None:
    page = page_of(window, key)
    if key in REFERENCES:
        REFERENCES[key](page).set_path(str(tmp_path / "input.safetensors"))

    output_of(page).browse_button.click()

    assert starts == [str(folders[KIND_OF_PAGE[key]])]


def test_convert_opens_in_the_folder_of_the_kind_of_its_file(
    window: MainWindow,
    tmp_path: Path,
    folders: dict[OutputKind, Path],
    starts: list[str],  # noqa: F811
) -> None:
    files = make_files(tmp_path / "models")
    page = convert_page_of(window)

    for name in ("ckpt", "kohya"):
        page.fields.file.set_path(str(files[name]))
        settle(page)
        page.fields.output.browse_button.click()

    assert starts == [str(folders[OutputKind.CHECKPOINT]), str(folders[OutputKind.LORA])]


def test_a_folder_chosen_in_the_settings_is_saved_at_once_and_used(
    make_window: MakeWindow,
    settings_path: Path,
    tmp_path: Path,
    starts: list[str],  # noqa: F811
) -> None:
    window = make_window()
    box = window.settings_page.output_box
    heard: list[object] = []
    window.settings_page.settings_saved.connect(heard.append)
    picker = box.pickers[OutputKind.CHECKPOINT]

    picker.edit.setText(str(tmp_path))
    picker.edit.editingFinished.emit()
    picker.edit.editingFinished.emit()  # nothing new to save

    assert load_settings(settings_path).checkpoint_output_dir == tmp_path
    assert len(heard) == 1 and "saved" in box.message_label.text()
    output_of(page_of(window, "merge")).browse_button.click()
    assert starts == [str(tmp_path)]


def test_a_folder_that_is_not_there_is_not_saved_and_says_what_to_do(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    box = make_window().settings_page.output_box
    picker = box.pickers[OutputKind.LORA]

    picker.edit.setText(str(tmp_path / "gone"))
    picker.edit.editingFinished.emit()

    assert load_settings(settings_path).lora_output_dir is None
    assert "not saved" in box.notes[OutputKind.LORA].text()


def test_a_refusal_stays_until_it_is_fixed_or_dropped(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    page = make_window().settings_page
    box, wrong = page.output_box, str(tmp_path / "gone")
    lora, note = box.pickers[OutputKind.LORA], box.notes[OutputKind.LORA]
    lora.edit.setText(wrong)
    lora.edit.editingFinished.emit()

    box.pickers[OutputKind.CHECKPOINT].edit.editingFinished.emit()  # the other field, unchanged
    box.pickers[OutputKind.CHECKPOINT].edit.setText(str(tmp_path))
    box.pickers[OutputKind.CHECKPOINT].edit.editingFinished.emit()
    page.save_button.click()  # reads the file again
    assert lora.path() == wrong and "not saved" in note.text()
    assert load_settings(settings_path).checkpoint_output_dir == tmp_path

    lora.edit.setText(str(tmp_path))
    lora.edit.editingFinished.emit()
    assert "not saved" not in note.text()
    assert load_settings(settings_path).lora_output_dir == tmp_path

    lora.edit.setText(wrong)
    lora.edit.editingFinished.emit()
    page.reload_button.click()
    assert lora.path() == str(tmp_path) and "not saved" not in note.text()


def test_the_other_choices_saved_later_keep_the_output_folders(
    make_window: MakeWindow, settings_path: Path, folders: dict[OutputKind, Path]
) -> None:
    page = make_window().settings_page
    assert page.output_box.pickers[OutputKind.LORA].path() == str(folders[OutputKind.LORA])

    page.gpu_spin.setValue(1)
    page.save_button.click()

    saved = load_settings(settings_path)
    assert saved.gpu_index == 1 and saved.lora_output_dir == folders[OutputKind.LORA]


def test_a_saved_folder_that_is_gone_has_a_warning(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    save_settings(settings_path, Settings(lora_output_dir=tmp_path / "gone"))
    window = make_window()
    window.show()
    window.show_page("settings")
    window.settings_page.show_tab("folders")  # the box is in this tab (M5r2)
    note = window.settings_page.output_box.notes[OutputKind.LORA]

    qtbot.waitUntil(note.isVisible, timeout=3000)

    assert "not there now" in note.text()


def test_a_settings_file_that_cannot_be_read_turns_the_folders_off(
    make_window: MakeWindow, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text("not json", encoding="utf-8")

    box = make_window().settings_page.output_box

    assert not any(picker.isEnabled() for picker in box.pickers.values())
