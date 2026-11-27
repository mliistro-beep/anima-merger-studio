"""The Preview page, Blocks mode: the LoRA analysed, the groups, the ranking and the sheet."""

from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QTableWidget
from pytestqt.qtbot import QtBot

from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_blocks_form import BlocksForm
from anima_merger.viewmodel.preview_grid_memory import BLOCKS_MODE
from tests.unit.bake_helpers import make_lora

from .conftest import MakeWindow
from .grid_helpers import blocks_child, blocks_mode
from .preview_helpers import fill, make_files, out_of, preview_page_of, settle, wait_job


def cell(table: QTableWidget, row: int, column: int) -> str:
    item = table.item(row, column)
    assert item is not None
    return item.text()


def args_of(window: MainWindow) -> tuple[str, ...]:
    return window.worker.queue.snapshots()[-1].args


def test_the_blocks_mode_needs_a_lora_and_says_so(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(blocks_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")

    blocks_mode(page)

    assert page.blocks_fields.isVisible() and not page.grid_fields.isVisible()
    assert not page.start_button.isEnabled()
    assert "at least one LoRA" in page.todo_label.text()
    assert "6 images" in page.blocks_fields.cells_label.text()


def test_the_lora_analysed_goes_first_in_the_command(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, first = make_files(tmp_path / "models")
    second = make_lora(tmp_path / "models", "second.safetensors")
    window = make_window(blocks_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [first, second])
    blocks_mode(page)
    combo = page.blocks_fields.lora_combo
    assert combo.count() == 2 and "second.safetensors" in combo.itemText(1)

    combo.setCurrentIndex(1)
    settle(page)
    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    loras = [arg for arg in args if arg.startswith("--lora=")]
    assert args[0] == "blocks" and args[-1] == "--check"
    assert loras == [f"--lora={second}", f"--lora={first}"]
    assert "--groups=4" in args and "--value=0.0" in args
    assert "could be made" in page.result_label.text()


def test_start_shows_the_sheet_and_the_groups_ranked(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(blocks_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    blocks_mode(page)
    page.blocks_fields.groups_edit.setText("3")
    settle(page)

    page.start_button.click()
    wait_job(page)

    folder = out_of(args_of(window))
    assert folder.name.startswith("blocks_base_")
    box = page.blocks_result
    assert box.isVisible() and box.sheet_view.has_image()
    table = box.ranking_table
    assert table.rowCount() == 3
    assert cell(table, 0, 0) == "blocks 2 @0" and cell(table, 0, 2) == "75%"
    assert "ready" in page.result_label.text()
    assert not page.grid_result.isVisible()


def test_a_list_of_blocks_in_advanced_mode_replaces_the_groups(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(blocks_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    blocks_mode(page)
    assert page.blocks_fields.blocks_edit.isVisible()

    page.blocks_fields.blocks_edit.setText("0-6,7-13")
    page.blocks_fields.value_edit.setText("0.5")
    settle(page)
    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    assert "--blocks=0-6,7-13" in args and "--value=0.5" in args
    assert not any(arg.startswith("--groups") for arg in args)


def test_a_wrong_value_blocks_start(make_window: MakeWindow, qtbot: QtBot, tmp_path: Path) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(blocks_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    blocks_mode(page)

    page.blocks_fields.value_edit.setText("1")
    settle(page)

    assert not page.start_button.isEnabled()
    assert "leaves the blocks as they are" in page.todo_label.text()


def test_the_options_of_the_blocks_mode_are_remembered(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    first = make_window(blocks_child())
    page = preview_page_of(first)
    blocks_mode(page)
    page.blocks_fields.groups_edit.setText("6")
    page.blocks_fields.value_edit.setText("0.5")
    settle(page)

    second = make_window(blocks_child())
    again = preview_page_of(second)
    settle(again)

    assert again.mode == BLOCKS_MODE
    assert again.blocks_fields.current_blocks() == BlocksForm(lora="", groups="6", value="0.5")


def test_every_help_button_of_the_blocks_mode_has_its_card(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(blocks_child())
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    blocks_mode(page)

    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    assert {"blocks.groups", "blocks.value", "blocks.blocks", "blocks.check"} <= keys
    assert all(button.view().found for button in buttons)


def test_the_blocks_mode_speaks_italian(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    from anima_merger.i18n import set_language

    set_language("it")
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(blocks_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    blocks_mode(page)

    assert page.mode_bar.buttons[BLOCKS_MODE].text() == "Blocchi"
    page.start_button.click()
    wait_job(page)
    assert "L'analisi dei blocchi è pronta" in page.result_label.text()
    header = page.blocks_result.ranking_table.horizontalHeaderItem(2)
    assert header is not None and header.text() == "Quota dell'effetto"


def test_back_in_simple_mode_the_hidden_list_of_blocks_is_not_used(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(blocks_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    blocks_mode(page)
    page.blocks_fields.blocks_edit.setText("0-6,7-13")
    settle(page)
    assert "4 images" in page.blocks_fields.cells_label.text()

    window.modes.set_mode(UiMode.SIMPLE)
    settle(page)
    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    assert "--groups=4" in args and not any(arg.startswith("--blocks") for arg in args)
    assert "6 images" in page.blocks_fields.cells_label.text()


def test_the_lora_analysed_follows_its_file_when_the_list_changes(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, first = make_files(tmp_path / "models")
    second = make_lora(tmp_path / "models", "second.safetensors")
    window = make_window(blocks_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [first, second])
    blocks_mode(page)
    page.blocks_fields.lora_combo.setCurrentIndex(1)  # second.safetensors
    settle(page)

    rows = page.fields.lora_list.row_widgets()
    rows[0].remove_button.click()  # first.safetensors leaves: second is now LoRA 1
    settle(page)

    assert page.blocks_fields.current_blocks().lora == "1"
    assert "second.safetensors" in page.blocks_fields.lora_combo.currentText()

    page.fields.lora_list.row_widgets()[0].remove_button.click()  # the LoRA chosen leaves
    fill(page, checkpoint, "1girl", [first])
    settle(page)

    assert page.blocks_fields.current_blocks().lora == ""
    assert not page.start_button.isEnabled()
    assert "no longer in the list" in page.todo_label.text()
