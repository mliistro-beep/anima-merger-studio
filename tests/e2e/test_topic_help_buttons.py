"""The ? buttons that open the cards of the topics `anima` and `app` (M4.10d3), and the two of
the Settings page that open cards of `setup`."""

import pytest
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from anima_merger.guide import load_guide
from anima_merger.i18n import current_language
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.block_weights import BlockWeightsWidget
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.model_picker import ModelPicker

from .conftest import MakeWindow
from .helpers import label_texts


@pytest.fixture
def window(make_window: MakeWindow) -> MainWindow:
    made = make_window()
    made.show()
    return made


def page_of_key(window: MainWindow, key: str) -> QWidget:
    window.show_page(key)
    page = window.stack.currentWidget()
    assert page is not None
    return page


def button_of(widget: QWidget, key: str) -> HelpButton:
    found = [button for button in widget.findChildren(HelpButton) if button.key() == key]
    assert len(found) == 1, key
    return found[0]


def assert_opens_its_card(button: HelpButton) -> None:
    button.click()

    assert button.dialog is not None
    title = load_guide(current_language()).card(button.key()).title
    assert title in label_texts(button.dialog)


@pytest.mark.parametrize(
    "key",
    [
        "setup.data-dir",
        "setup.limit.images-folder",
        "app.limit.graphics-card",
        "app.limit.language",
        "app.limit.settings-file",
        "models.limit.states",
    ],
)
def test_the_settings_page_explains_its_fields(window: MainWindow, key: str) -> None:
    assert_opens_its_card(button_of(page_of_key(window, "settings"), key))


def test_the_queue_page_explains_the_queue(window: MainWindow) -> None:
    assert_opens_its_card(button_of(page_of_key(window, "queue"), "app.limit.queue"))


def test_the_advanced_mode_box_has_its_card(window: MainWindow) -> None:
    button = window.modes_help

    assert button.key() == "app.limit.modes"
    assert_opens_its_card(button)


def test_a_model_field_explains_the_generations(qtbot: QtBot) -> None:
    picker = ModelPicker("Checkpoint", "checkpoint")
    qtbot.addWidget(picker)
    picker.show()

    assert_opens_its_card(button_of(picker, "anima.limit.generations"))


def test_the_block_weights_explain_the_blocks(qtbot: QtBot) -> None:
    weights = BlockWeightsWidget(28)
    qtbot.addWidget(weights)
    weights.show()

    assert_opens_its_card(button_of(weights, "anima.limit.blocks"))


@pytest.mark.parametrize(
    "page", ["merge", "bake", "lora-merge", "lora-resize", "extract", "compat-fix"]
)
def test_load_recipe_has_its_card(window: MainWindow, page: str) -> None:
    assert_opens_its_card(button_of(page_of_key(window, page), "app.limit.recipe"))
