"""The Merge page never gives model B by default (M4.10f1 fix): the block weights start empty and
the flat preset says what its one value means."""

from pathlib import Path

from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.merge_form import WeightsSource

from .merge_helpers import page_of, settle, tiny


def test_the_block_weights_start_empty_and_the_page_asks_for_them(
    window: MainWindow, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    page = page_of(window)
    fields = page.fields
    fields.source_combo.setCurrentIndex(fields.source_combo.findData(WeightsSource.MANUAL.value))
    fields.pickers[0].set_path(str(tiny(tmp_path, "a.safetensors")))
    fields.pickers[1].set_path(str(tiny(tmp_path, "b.safetensors", seed=2)))
    fields.output.set_path(str(tmp_path / "out.safetensors"))
    settle(page)

    assert fields.weights.text() == ""
    assert fields.weights.text_edit.placeholderText()
    assert "needs weights" in page.todo_label.text()
    assert not page.start_button.isEnabled()

    fields.weights.set_text("global=0.5")
    settle(page)

    assert page.todo_label.text() == ""
    assert page.start_button.isEnabled()


def test_the_flat_preset_says_that_an_empty_upper_value_gives_b(window: MainWindow) -> None:
    page = page_of(window)
    combo = page.fields.preset_combo

    combo.setCurrentIndex(combo.findData("flat"))

    assert "B unchanged" in page.fields.preset_words_label.text()


def test_the_empty_editor_says_so_and_refuses_to_copy_nothing(window: MainWindow) -> None:
    editor = page_of(window).fields.weights

    assert "No weights given yet" in editor.message_label.text()
    editor.copy_button.click()
    assert "no weights yet" in editor.message_label.text()

    editor.set_text("global=0.5")
    assert editor.message_label.text() == ""
