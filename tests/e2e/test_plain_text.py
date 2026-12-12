"""File names and texts of other people are shown as typed, never read as HTML."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import Qt as GuiQt
from PySide6.QtWidgets import QMessageBox, QPushButton, QWidget
from pytestqt.qtbot import QtBot

from anima_merger.ui.library_tables import detail_table, fill_rows
from anima_merger.ui.main_window import ask_to_replace, ask_to_stop_jobs, tell_still_stopping
from anima_merger.ui.widgets.block_weights import BlockWeightsWidget
from anima_merger.ui.widgets.images_folder import _show_open
from anima_merger.ui.widgets.labels import plain_tooltip
from anima_merger.viewmodel.library_detail import DetailRow

MARKUP = "<b>x</b> <img src='file:///x.png'>.safetensors"


@pytest.fixture
def boxes(monkeypatch: pytest.MonkeyPatch) -> list[QMessageBox]:
    """The message boxes the code opens, each answered Yes at once."""
    shown: list[QMessageBox] = []

    def answer(box: QMessageBox) -> QMessageBox.StandardButton:
        shown.append(box)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "exec", answer)
    return shown


def test_the_boxes_of_the_window_show_plain_text(qtbot: QtBot, boxes: list[QMessageBox]) -> None:
    parent = QWidget()
    qtbot.addWidget(parent)

    assert ask_to_replace(parent, MARKUP)
    assert ask_to_stop_jobs(parent, 2)
    tell_still_stopping(parent, MARKUP)

    assert [box.textFormat() for box in boxes] == [Qt.TextFormat.PlainText] * 3
    assert boxes[0].text() == MARKUP and boxes[2].text() == MARKUP


def test_the_question_of_the_weights_file_shows_plain_text(
    qtbot: QtBot, boxes: list[QMessageBox], tmp_path: Path
) -> None:
    widget = BlockWeightsWidget(28)
    qtbot.addWidget(widget)
    target = tmp_path / "<b>w<b>.txt"
    target.write_text("old", encoding="utf-8")

    widget.export_file(tmp_path / "<b>w<b>")

    assert boxes[0].textFormat() == Qt.TextFormat.PlainText and "<b>w<b>" in boxes[0].text()
    assert target.read_text(encoding="utf-8") != "old"


def test_a_tooltip_with_markup_is_shown_as_typed(qtbot: QtBot) -> None:
    table = detail_table(("Field", "Value", ""), 1)
    qtbot.addWidget(table)

    fill_rows(table, [DetailRow("Title", MARKUP, ""), DetailRow("Name", "a & b", "")])

    item, plain = table.item(0, 1), table.item(1, 1)
    assert item is not None and plain is not None
    assert GuiQt.mightBeRichText(item.toolTip())
    assert "&lt;b&gt;x&lt;/b&gt;" in item.toolTip() and "<img" not in item.toolTip()
    assert plain.toolTip() == "a & b" and plain_tooltip("") == ""


def test_a_folder_named_with_markup_is_shown_as_typed_by_its_button(qtbot: QtBot) -> None:
    button = QPushButton()
    qtbot.addWidget(button)

    _show_open(button, Path("/pictures/<b>x</b>"), exists=True, missing="")

    assert "&lt;b&gt;x&lt;/b&gt;" in button.toolTip()
