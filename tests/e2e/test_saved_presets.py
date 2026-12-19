"""The presets of the user in the block weights editor: save, use, delete, and two editors."""

from pathlib import Path

import pytest
from PySide6.QtGui import QShowEvent, QStandardItemModel
from pytestqt.qtbot import QtBot

from anima_merger.runtime.weight_presets import (
    delete_preset,
    load_presets,
    new_preset,
    save_preset,
    weight_presets_path,
)
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.block_weights import BlockWeightsWidget
from anima_merger.ui.widgets.lora_list import WeightsDialog
from anima_merger.ui.widgets.saved_presets import SavedPresetsBar

from .merge_helpers import page_of

TEXT = "global=0.5, blocks.0-13=0.2, mlp=0.8"


def make(
    qtbot: QtBot, settings_path: Path, blocks: int = 28, *, may_be_empty: bool = False
) -> BlockWeightsWidget:
    widget = BlockWeightsWidget(blocks, settings_path=settings_path, may_be_empty=may_be_empty)
    qtbot.addWidget(widget)
    widget.show()
    return widget


def bar_of(widget: BlockWeightsWidget) -> SavedPresetsBar:
    assert widget.saved_presets is not None
    return widget.saved_presets


def save_as(widget: BlockWeightsWidget, name: str | None, *, replace: bool = True) -> list[str]:
    """Press Save as preset and answer its questions; the questions that were asked."""
    asked: list[str] = []
    bar = bar_of(widget)
    bar.ask_name = lambda _proposed: name

    def confirm(_title: str, text: str) -> bool:
        asked.append(text)
        return replace

    bar.confirm = confirm
    bar.save_button.click()
    return asked


def listed(widget: BlockWeightsWidget) -> dict[str, bool]:
    """The lines below the presets of the app, and whether each can be chosen."""
    model = widget.preset_combo.model()
    assert isinstance(model, QStandardItemModel)
    first = widget.preset_combo.findText("Your presets")
    if first < 0:
        return {}
    return {
        widget.preset_combo.itemText(i): model.item(i).isEnabled()
        for i in range(first + 1, widget.preset_combo.count())
    }


def test_weights_are_saved_under_a_name_and_used_again(qtbot: QtBot, settings_path: Path) -> None:
    widget = make(qtbot, settings_path)
    assert listed(widget) == {}
    widget.set_text(TEXT)

    assert save_as(widget, " My style ") == []

    assert listed(widget) == {"My style (28 blocks)": True}
    assert widget.preset_combo.currentText() == "My style (28 blocks)"
    assert "'My style' saved for 28 blocks" in widget.message_label.text()
    widget.set_text("global=1")
    widget.apply_button.click()
    assert widget.text() == TEXT


def test_the_low_and_high_values_are_only_for_the_presets_of_the_app(
    qtbot: QtBot, settings_path: Path
) -> None:
    widget = make(qtbot, settings_path)
    save_as(widget, "mine")

    assert not widget.low_spin.isEnabled() and not widget.high_spin.isEnabled()
    assert "exactly as they were saved" in widget.low_spin.toolTip()

    widget.preset_combo.setCurrentIndex(widget.preset_combo.findData("flat"))
    assert widget.low_spin.isEnabled() and "curve is 0" in widget.low_spin.toolTip()


def test_a_preset_for_other_blocks_is_off_with_the_reason(
    qtbot: QtBot, settings_path: Path
) -> None:
    widget = make(qtbot, settings_path)
    save_as(widget, "mine")

    widget.set_block_count(40)

    assert listed(widget) == {"mine (28 blocks)": False}
    assert widget.preset_combo.currentIndex() == 0
    model = widget.preset_combo.model()
    assert isinstance(model, QStandardItemModel)
    tip = model.item(widget.preset_combo.count() - 1).toolTip()
    assert "written for 28 blocks" in tip and "has 40" in tip
    widget.set_block_count(28)
    assert listed(widget) == {"mine (28 blocks)": True}


@pytest.mark.parametrize("answer", [True, False])
def test_a_name_already_used_is_replaced_only_after_a_yes(
    qtbot: QtBot, settings_path: Path, answer: bool
) -> None:
    path = weight_presets_path(settings_path)
    save_preset(path, new_preset("Mine", 40, "global=0.9"))
    widget = make(qtbot, settings_path)
    widget.set_text(TEXT)

    asked = save_as(widget, "mine", replace=answer)

    assert len(asked) == 1 and "'Mine', for 40 blocks" in asked[0]
    (kept,) = load_presets(path).presets
    assert kept.weights == (TEXT if answer else "global=0.9")
    assert ("saved for" if answer else "unchanged") in widget.message_label.text()


def test_a_refused_name_says_why_and_is_offered_again(qtbot: QtBot, settings_path: Path) -> None:
    widget = make(qtbot, settings_path)

    save_as(widget, "flat")

    assert "preset of the app" in widget.message_label.text()
    offered: list[str] = []
    bar_of(widget).ask_name = lambda proposed: offered.append(proposed)
    bar_of(widget).save_button.click()
    assert offered == ["flat"] and not weight_presets_path(settings_path).exists()


def test_an_empty_editor_has_nothing_to_save(qtbot: QtBot, settings_path: Path) -> None:
    widget = make(qtbot, settings_path, may_be_empty=True)
    bar_of(widget).ask_name = lambda _proposed: pytest.fail("asked for a name")

    bar_of(widget).save_button.click()

    assert "no weights yet" in widget.message_label.text()


@pytest.mark.parametrize("answer", [True, False])
def test_a_preset_is_deleted_only_after_a_yes(
    qtbot: QtBot, settings_path: Path, answer: bool
) -> None:
    widget = make(qtbot, settings_path)
    bar = bar_of(widget)
    assert not bar.delete_button.isEnabled()
    widget.set_text(TEXT)
    save_as(widget, "mine")
    bar.confirm = lambda _title, _text: answer

    bar.delete_button.click()

    assert bool(load_presets(weight_presets_path(settings_path)).presets) is not answer
    assert listed(widget) == ({} if answer else {"mine (28 blocks)": True})
    assert widget.text() == TEXT and bar.delete_button.isEnabled() is not answer


@pytest.mark.parametrize("deleted", [True, False])
def test_a_preset_changed_by_another_editor_is_not_deleted(
    qtbot: QtBot, settings_path: Path, deleted: bool
) -> None:
    path = weight_presets_path(settings_path)
    widget = make(qtbot, settings_path)
    save_as(widget, "mine")
    if deleted:
        delete_preset(path, "mine")
    else:
        save_preset(path, new_preset("mine", 28, TEXT))
    bar_of(widget).confirm = lambda _title, _text: pytest.fail("asked")

    bar_of(widget).delete_button.click()

    assert "another window" in widget.message_label.text()
    assert len(load_presets(path).presets) == (0 if deleted else 1)


def test_a_damaged_file_is_told_and_kept_and_the_presets_of_the_app_still_work(
    qtbot: QtBot, settings_path: Path
) -> None:
    path = weight_presets_path(settings_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("not json", encoding="utf-8")
    widget = make(qtbot, settings_path)

    assert widget.preset_combo.findText("Your presets cannot be read (point here to see why)") > 0
    save_as(widget, "mine")
    assert "not valid" in widget.message_label.text()
    assert path.read_text(encoding="utf-8") == "not json"
    widget.preset_combo.setCurrentIndex(widget.preset_combo.findData("flat"))
    widget.apply_button.click()
    assert widget.message_label.text() == ""


def test_the_editor_of_a_lora_and_the_merge_page_share_the_presets(
    qtbot: QtBot, window: MainWindow, settings_path: Path
) -> None:
    merge = page_of(window).fields.weights
    dialog = WeightsDialog(28, TEXT, settings_path=settings_path)
    qtbot.addWidget(dialog)
    dialog.show()
    save_as(dialog.editor, "shared")

    merge.showEvent(QShowEvent())

    assert listed(merge) == {"shared (28 blocks)": True}


def test_without_a_settings_file_the_editor_has_only_the_presets_of_the_app(qtbot: QtBot) -> None:
    widget = BlockWeightsWidget(28)
    qtbot.addWidget(widget)

    assert widget.saved_presets is None
