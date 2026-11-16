"""The block weights widget: spin boxes and compact text kept in sync, presets, files."""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog
from pytestqt.qtbot import QtBot

from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_presets import PRESETS
from anima_merger.ui.widgets.block_weights import BlockWeightsWidget
from anima_merger.viewmodel.weights_edit import NEUTRAL_TEXT, SLIDER_MAX, SLIDER_MIN


def make(qtbot: QtBot, blocks: int = 28) -> BlockWeightsWidget:
    widget = BlockWeightsWidget(blocks)
    qtbot.addWidget(widget)
    widget.show()
    return widget


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_there_is_one_spin_box_per_block_and_group(qtbot: QtBot, blocks: int) -> None:
    widget = make(qtbot, blocks)

    assert len(widget.spins) == blocks + 4
    assert widget.text() == NEUTRAL_TEXT
    assert {spin.value() for spin in widget.spins} == {1.0}


def test_the_range_and_step_are_the_ones_of_the_command_line(qtbot: QtBot) -> None:
    spin = make(qtbot).spins[0]

    assert (spin.minimum(), spin.maximum()) == (SLIDER_MIN, SLIDER_MAX)
    assert spin.decimals() == 3
    assert spin.singleStep() == 0.05


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_moving_a_spin_box_updates_the_text(qtbot: QtBot, blocks: int) -> None:
    widget = make(qtbot, blocks)
    emitted: list[object] = []
    widget.weights_changed.connect(emitted.append)

    widget.spins[5].setValue(0.4)

    assert "0.4" in widget.text()
    assert widget.weights().group_weight(widget.group_names()[5]) == 0.4
    assert isinstance(emitted[-1], BlockWeights)
    assert widget.message_label.text() == ""


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_typing_the_text_moves_the_spin_boxes(qtbot: QtBot, blocks: int) -> None:
    widget = make(qtbot, blocks)

    widget.text_edit.setText("global=0.5, blocks.0-13=0.2")
    widget.text_edit.textEdited.emit("global=0.5, blocks.0-13=0.2")

    names = widget.group_names()
    values = {name: spin.value() for name, spin in zip(names, widget.spins, strict=True)}
    assert values["blocks.0"] == 0.2 and values["blocks.13"] == 0.2
    assert values["blocks.14"] == 0.5 and values["final_layer"] == 0.5


def type_text(widget: BlockWeightsWidget, text: str) -> None:
    widget.text_edit.setText(text)
    widget.text_edit.textEdited.emit(text)


def test_invalid_text_shows_the_message_only_when_the_field_is_left(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.set_text("global=0.5")

    type_text(widget, "global=abc")

    assert widget.message_label.text() == ""  # still typing: no message on every key
    assert {spin.value() for spin in widget.spins} == {0.5}
    assert widget.text() == "global=0.5"

    widget.text_edit.editingFinished.emit()

    assert "not a number" in widget.message_label.text()
    assert {spin.value() for spin in widget.spins} == {0.5}
    assert widget.text() == "global=0.5"


def test_leaving_the_field_puts_the_last_valid_text_back_and_says_so(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.set_text("global=0.5")
    type_text(widget, "global=abc")

    widget.text_edit.editingFinished.emit()

    assert widget.text_edit.text() == "global=0.5"
    assert "not a number" in widget.message_label.text()
    assert "replaced by the last valid weights" in widget.message_label.text()


def test_a_valid_text_still_syncs_live_while_typing(qtbot: QtBot) -> None:
    widget = make(qtbot)
    seen: list[BlockWeights] = []
    widget.weights_changed.connect(seen.append)

    type_text(widget, "global=0.25")

    assert {spin.value() for spin in widget.spins} == {0.25}
    assert len(seen) == 1


def test_fixing_the_text_before_leaving_shows_no_message(qtbot: QtBot) -> None:
    widget = make(qtbot)
    type_text(widget, "global=abc")
    type_text(widget, "global=0.4")

    widget.text_edit.editingFinished.emit()

    assert widget.message_label.text() == ""
    assert widget.text() == "global=0.4"


def test_a_valid_text_clears_the_message(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.set_text("nonsense")
    assert widget.message_label.text()

    assert widget.set_text("global=2")
    assert widget.message_label.text() == ""


def test_the_text_of_the_widget_is_never_read_as_markup(qtbot: QtBot) -> None:
    widget = make(qtbot)

    widget.set_text("global=<b>x</b>")

    assert "<b>" in widget.message_label.text()
    assert widget.message_label.textFormat().name == "PlainText"


def test_every_preset_can_be_applied(qtbot: QtBot) -> None:
    widget = make(qtbot, 40)
    assert [widget.preset_combo.itemData(i) for i in range(1, widget.preset_combo.count())] == list(
        PRESETS
    )

    for index in range(1, widget.preset_combo.count()):
        widget.preset_combo.setCurrentIndex(index)
        widget.apply_button.click()
        assert widget.message_label.text() == ""
        assert len(widget.weights().blocks) == 44


def test_a_preset_uses_the_low_and_high_values(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.low_spin.setValue(0.2)
    widget.high_spin.setValue(0.8)
    widget.preset_combo.setCurrentIndex(widget.preset_combo.findData("ramp_up"))

    widget.apply_button.click()

    assert widget.spins[3].value() >= 0.2
    assert max(spin.value() for spin in widget.spins) == pytest.approx(0.8)


def test_a_preset_with_swapped_bounds_shows_the_message(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.low_spin.setValue(0.9)
    widget.high_spin.setValue(0.1)
    widget.preset_combo.setCurrentIndex(widget.preset_combo.findData("flat"))

    widget.apply_button.click()

    assert "lower bound" in widget.message_label.text()


def test_applying_with_no_preset_chosen_does_nothing(qtbot: QtBot) -> None:
    widget = make(qtbot)

    widget.apply_button.click()

    assert widget.text() == NEUTRAL_TEXT


def test_a_new_block_count_rebuilds_the_boxes_and_keeps_a_text_that_fits(qtbot: QtBot) -> None:
    widget = make(qtbot, 40)
    widget.set_text("global=0.5, blocks.0-9=0.2")

    widget.set_block_count(28)

    assert len(widget.spins) == 32
    assert widget.text() == "global=0.5, blocks.0-9=0.2"
    assert widget.spins[3].value() == 0.2


def test_a_text_that_does_not_fit_the_new_model_is_reset_with_a_notice(qtbot: QtBot) -> None:
    widget = make(qtbot, 52)
    widget.set_text("blocks.45=0.2")

    widget.set_block_count(28)

    assert widget.text() == NEUTRAL_TEXT
    assert "reset" in widget.message_label.text()


def test_the_same_block_count_changes_nothing(qtbot: QtBot) -> None:
    widget = make(qtbot, 28)
    first = widget.spins[0]

    widget.set_block_count(28)

    assert widget.spins[0] is first


def test_an_unknown_block_count_is_refused_with_words(qtbot: QtBot) -> None:
    widget = make(qtbot, 28)

    widget.set_block_count(33)

    assert len(widget.spins) == 32
    assert "33" in widget.message_label.text()


def test_the_tooltip_says_components_stay_in_the_text(qtbot: QtBot) -> None:
    widget = make(qtbot)

    assert "component" in widget.toolTip()
    assert "component" in widget.text_edit.toolTip()
    assert "component" in widget.spins[0].toolTip()


def test_a_component_in_the_text_survives_moving_a_spin_box(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.set_text("global=1, mlp=0.5")

    widget.spins[4].setValue(0.3)

    assert "mlp=0.5" in widget.text()


def test_a_spin_value_the_weights_refuse_goes_back_with_a_message(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.set_text("global=1, mlp=0.5")

    widget.spins[4].setValue(SLIDER_MAX)  # times the mlp factor still within the limit
    assert widget.message_label.text() == ""
    widget.set_text("global=1, mlp=2")
    widget.spins[4].setValue(SLIDER_MAX)

    assert "limit" in widget.message_label.text()
    assert widget.spins[4].value() == 1.0


def test_copy_and_paste_go_through_the_clipboard(qtbot: QtBot) -> None:
    widget = make(qtbot)
    widget.set_text("global=0.3, mlp=0.5")

    widget.copy_button.click()
    clipboard = QApplication.clipboard()
    assert clipboard.text() == "global=0.3, mlp=0.5"

    other = make(qtbot)
    clipboard.setText("  global=0.9  ")
    other.paste_button.click()
    assert other.text() == "global=0.9"
    assert {spin.value() for spin in other.spins} == {0.9}


def test_pasting_something_invalid_shows_the_message(qtbot: QtBot) -> None:
    widget = make(qtbot)
    QApplication.clipboard().setText("global=zzz")

    widget.paste_button.click()

    assert "not a number" in widget.message_label.text()
    assert widget.text() == NEUTRAL_TEXT


def test_the_weights_are_saved_to_a_file_and_loaded_back(qtbot: QtBot, tmp_path: Path) -> None:
    widget = make(qtbot)
    widget.set_text("global=0.3, blocks.2-5=0.7")
    path = tmp_path / "weights.txt"

    widget.export_file(path)
    other = make(qtbot)
    other.import_file(path)

    assert other.text() == "global=0.3, blocks.2-5=0.7"
    assert other.spins[5].value() == 0.7


def test_a_missing_file_shows_a_message(qtbot: QtBot, tmp_path: Path) -> None:
    widget = make(qtbot)

    widget.import_file(tmp_path / "none.txt")

    assert "not a file" in widget.message_label.text()
    assert widget.text() == NEUTRAL_TEXT


def test_a_file_that_cannot_be_written_shows_a_message(qtbot: QtBot, tmp_path: Path) -> None:
    widget = make(qtbot)

    widget.export_file(tmp_path / "missing-folder" / "w.txt")

    assert "folder" in widget.message_label.text()


def test_the_file_buttons_do_nothing_when_the_dialog_is_cancelled(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))
    widget = make(qtbot)

    widget.load_button.click()
    widget.save_button.click()

    assert widget.text() == NEUTRAL_TEXT
    assert widget.message_label.text() == ""


def test_saving_to_a_name_that_becomes_an_existing_file_asks_first(
    qtbot: QtBot, tmp_path: Path
) -> None:
    widget = make(qtbot)
    widget.set_text("global=0.3")
    (tmp_path / "w.txt").write_text("old", encoding="utf-8")
    asked: list[Path] = []

    def refuse(path: Path) -> bool:
        asked.append(path)
        return False

    widget.export_file(tmp_path / "w", confirm_replace=refuse)

    assert asked == [tmp_path / "w.txt"]
    assert (tmp_path / "w.txt").read_text(encoding="utf-8") == "old"
    assert "not saved" in widget.message_label.text().lower()

    widget.export_file(tmp_path / "w", confirm_replace=lambda _p: True)

    assert (tmp_path / "w.txt").read_text(encoding="utf-8") == "global=0.3"
    assert widget.message_label.text() == ""


def test_the_default_question_is_a_message_box(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PySide6.QtWidgets import QMessageBox

    questions: list[str] = []

    def no(parent: object, title: str, text: str, *args: object) -> QMessageBox.StandardButton:
        questions.append(text)
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, "question", no)
    widget = make(qtbot)
    (tmp_path / "w.txt").write_text("old", encoding="utf-8")

    widget.export_file(tmp_path / "w")

    assert len(questions) == 1 and "w.txt" in questions[0]
    assert (tmp_path / "w.txt").read_text(encoding="utf-8") == "old"


def test_the_file_buttons_use_the_chosen_file(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:

    path = tmp_path / "w.txt"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(path), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    widget = make(qtbot)
    widget.set_text("global=0.25")

    widget.save_button.click()
    widget.set_text("global=1")
    widget.load_button.click()

    assert widget.text() == "global=0.25"


def test_the_spin_boxes_use_a_point_like_the_text(qtbot: QtBot) -> None:
    widget = BlockWeightsWidget(28)
    qtbot.addWidget(widget)
    widget.spins[0].setValue(0.5)
    assert widget.spins[0].text() == "0.500"
    assert widget.low_spin.text() == "0.000"
