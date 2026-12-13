"""The ? buttons that open the cards of the topics `anima` and `app` (M4.10d3), and the two of
the Settings page that open cards of `setup`."""

import pytest
from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from anima_merger.guide import load_guide
from anima_merger.i18n import current_language
from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.ui.widgets.block_weights import BlockWeightsWidget
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.viewmodel.analysis_form import AnalysisMode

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
        "setup.limit.output-folders",
        "setup.limit.recent-files",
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


@pytest.mark.parametrize(
    ("mode", "key"),
    [("image", "generate.steps"), ("grid", "grid.steps"), ("blocks", "blocks.steps")],
)
def test_the_preview_form_opens_the_card_of_the_mode(
    window: MainWindow, mode: str, key: str
) -> None:
    page = page_of_key(window, "preview")
    assert isinstance(page, PreviewPage)

    page.set_mode(mode)

    keys = {button.key() for button in page.fields.findChildren(HelpButton)}
    assert key in keys
    assert_opens_its_card(button_of(page, key))


def test_a_preview_option_the_mode_lacks_keeps_the_image_card(window: MainWindow) -> None:
    page = page_of_key(window, "preview")
    assert isinstance(page, PreviewPage)

    page.set_mode("explore")

    keys = {button.key() for button in page.fields.findChildren(HelpButton)}
    assert "explore.model" not in keys  # Explore has no checkpoint field: it merges its own
    assert "generate.model" in keys


def test_the_analysis_saves_follow_the_mode(window: MainWindow) -> None:
    page = page_of_key(window, "analysis")
    assert isinstance(page, AnalysisPage)

    page.fields.set_mode(AnalysisMode.COMPARE)
    compare = {button.key() for button in page.saves.help_buttons.values()}
    page.fields.set_mode(AnalysisMode.FILE)
    analyze = {button.key() for button in page.saves.help_buttons.values()}

    assert compare == {"compare.json", "compare.csv"}
    assert analyze == {"analyze.json", "analyze.csv"}


def test_a_lora_row_added_in_a_mode_follows_it(window: MainWindow) -> None:
    page = page_of_key(window, "preview")
    assert isinstance(page, PreviewPage)
    page.set_mode("grid")

    page.fields.lora_list.add_row()

    keys = {button.key() for button in page.fields.findChildren(HelpButton)}
    assert {"grid.lora", "grid.strength"} <= keys
    assert "generate.lora" not in keys


def test_back_in_the_image_mode_the_form_opens_the_image_cards(window: MainWindow) -> None:
    page = page_of_key(window, "preview")
    assert isinstance(page, PreviewPage)
    page.set_mode("grid")

    page.set_mode("image")

    keys = {button.key() for button in page.fields.findChildren(HelpButton)}
    assert "generate.steps" in keys
    assert not any(key.startswith("grid.") for key in keys)
