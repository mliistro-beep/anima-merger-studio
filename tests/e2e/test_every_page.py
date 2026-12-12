"""Every page of the window, in both languages and both modes (M4.10e1).

For each page: every "?" names a card that exists in the language of the window; every option
card of the commands behind the page is on a "?" of the page, except the options that exist only
on the command line (listed below with the reason); in Italian no text of the page is still the
English source of a catalogue entry. The widgets of every inner mode are built with the page
(hidden ones too), so `findChildren` sees them all without switching; one row is added to every
LoRA list, since its "?" exist only with a row.
"""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QAbstractButton, QComboBox, QGroupBox, QLabel, QLineEdit, QWidget
from pytestqt.qtbot import QtBot

from anima_merger.guide import load_guide
from anima_merger.i18n import set_language
from anima_merger.i18n.catalogue import read_catalogue
from anima_merger.i18n.model import texts_root
from anima_merger.i18n.plurals import PLURAL_RULES
from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.pages import PAGES
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.lora_list import LoraList
from anima_merger.viewmodel.analysis_form import AnalysisMode
from anima_merger.viewmodel.convert_form import ConvertOperation
from anima_merger.viewmodel.preview_grid_memory import BLOCKS_MODE, EXPLORE_MODE, GRID_MODE

from .conftest import MakeWindow
from .runtime_helpers import Answers, make_dialog

LANGUAGES = ("en", "it")

# The commands whose option cards a page must show, each on a "?" with its own key.
PAGE_COMMANDS: dict[str, tuple[str, ...]] = {
    "merge": ("merge",),
    "bake": ("bake",),
    "lora-merge": ("lora-merge",),
    "lora-resize": ("lora-resize",),
    "extract": ("extract",),
    "analysis": ("analyze", "compare"),
    "compatibility": ("compat",),
    "compat-fix": ("compat-fix",),
    "preview": ("generate", "grid", "blocks", "explore"),
    "convert": ("convert", "remap"),
    "library": ("library",),
    "history": ("history",),
    "queue": (),
    "settings": ("setup", "models"),
}

# Options with no field on their page, and why: the card is still in the guide for the terminal
# (or, for a temporary merge, for the Merge page that sets the merge the Preview page receives).
NOT_ON_PAGE: dict[str, str] = {
    "compat.all-pairs": "the page has every pair: the list above the heat maps picks any of them",
    "generate.weights": "the weights of a temporary merge are set on the Merge page",
    "generate.preset": "the preset of a temporary merge is set on the Merge page",
    "generate.random-seed": "the random weights of a temporary merge are set on the Merge page",
    "grid.weights": "the weights of a temporary merge are set on the Merge page",
    "grid.preset": "the preset of a temporary merge is set on the Merge page",
    "grid.random-seed": "the random weights of a temporary merge are set on the Merge page",
    "generate.method": "the method of a temporary merge is set on the Merge page",
    "generate.low": "the lower value of a temporary merge is set on the Merge page",
    "generate.high": "the upper value of a temporary merge is set on the Merge page",
    "generate.new-blocks": "the new blocks of a temporary merge are set on the Merge page",
    "grid.method": "the method of a temporary merge is set on the Merge page",
    "grid.low": "the lower value of a temporary merge is set on the Merge page",
    "grid.high": "the upper value of a temporary merge is set on the Merge page",
    "grid.new-blocks": "the new blocks of a temporary merge are set on the Merge page",
    "grid.queue": "each grid of the page is a job of the queue of the app",
    "explore.weights": "an exploration draws the weights: none are given",
    "explore.preset": "an exploration draws the weights: no preset is given",
    "explore.random-seed": "an exploration has its own seed of the weights",
    "setup.check": "the Runtime and models window shows the same state at every opening",
    "setup.reinstall-app": "a step for developers who change the code of the app",
    "models.action": "the buttons of the Runtime and models window are the actions",
}


def window_in(make_window: MakeWindow, language: str, *, advanced: bool) -> MainWindow:
    set_language(language)
    window = make_window()
    window.show()
    window.advanced_check.setChecked(advanced)
    return window


def page_of(window: MainWindow, key: str) -> QWidget:
    window.show_page(key)
    page = window.stack.currentWidget()
    assert page is not None
    for loras in page.findChildren(LoraList):
        if loras.add_button.isEnabled():
            loras.add_button.click()
    return page


def keys_of_other_modes(page: QWidget) -> set[str]:
    """The "?" whose card follows an inner mode, read in each mode and then back in the first:
    the save buttons of the Analysis page, the shared form of the Preview page and the file
    fields of the Convert page."""
    if isinstance(page, AnalysisPage):
        page.fields.set_mode(AnalysisMode.COMPARE)
        keys = help_keys(page)
        page.fields.set_mode(AnalysisMode.FILE)
        return keys
    if isinstance(page, PreviewPage):
        first, keys = page.mode, set()
        for mode in (GRID_MODE, BLOCKS_MODE, EXPLORE_MODE):
            page.set_mode(mode)
            keys |= help_keys(page)
        page.set_mode(first)
        return keys
    if isinstance(page, ConvertPage):
        combo = page.fields.operation_combo
        first_index = combo.currentIndex()
        combo.setCurrentIndex(combo.findData(ConvertOperation.REMAP.value))
        keys = help_keys(page)
        combo.setCurrentIndex(first_index)
        return keys
    return set()


def help_keys(widget: QWidget, *, visible_only: bool = False) -> set[str]:
    buttons = widget.findChildren(HelpButton)
    return {b.key() for b in buttons if not visible_only or b.isVisible()}


def texts_of(widget: QWidget) -> set[str]:
    """The texts a user reads: labels, buttons, titles of groups, tool tips, the grey hints of
    empty fields and the items of the lists (an item that shows its own value, such as a
    precision, is a value, not a text)."""
    texts = {label.text() for label in widget.findChildren(QLabel)}
    texts |= {button.text() for button in widget.findChildren(QAbstractButton)}
    texts |= {group.title() for group in widget.findChildren(QGroupBox)}
    texts |= {child.toolTip() for child in widget.findChildren(QWidget)}
    texts |= {line.placeholderText() for line in widget.findChildren(QLineEdit)}
    for combo in widget.findChildren(QComboBox):
        items = ((combo.itemText(i), combo.itemData(i)) for i in range(combo.count()))
        texts |= {text for text, value in items if text != value}
    return {text for text in texts if text}


def italian_sources() -> set[str]:
    """The English sources whose Italian text is different."""
    catalogue = read_catalogue(texts_root(), "it", PLURAL_RULES["it"].forms)
    return {source for source, text in catalogue.texts.items() if text != source}


@pytest.mark.parametrize("advanced", [False, True], ids=["simple", "advanced"])
@pytest.mark.parametrize("language", LANGUAGES)
def test_every_help_button_names_a_card_of_the_language(
    make_window: MakeWindow, language: str, advanced: bool
) -> None:
    window = window_in(make_window, language, advanced=advanced)
    guide = load_guide(language)

    for spec in PAGES:
        page = page_of(window, spec.key)
        shown = help_keys(page, visible_only=True)
        assert shown, spec.key
        missing = sorted(key for key in help_keys(page) if key not in guide.cards)
        assert not missing, (spec.key, missing)


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_option_of_a_page_has_its_help_button(make_window: MakeWindow, language: str) -> None:
    window = window_in(make_window, language, advanced=True)
    guide = load_guide(language)

    for spec in PAGES:
        commands = PAGE_COMMANDS[spec.key]
        page = page_of(window, spec.key)
        keys = help_keys(page) | keys_of_other_modes(page)
        without = sorted(
            card.key
            for command in commands
            for card in guide.cards_of(command, "option")
            if card.key not in keys and card.key not in NOT_ON_PAGE
        )
        assert not without, (spec.key, without)


def test_the_options_not_on_a_page_are_real_option_cards() -> None:
    guide = load_guide("en")

    for key in NOT_ON_PAGE:
        assert guide.card(key).kind == "option", key


def test_every_page_of_the_window_is_in_the_sweep() -> None:
    assert set(PAGE_COMMANDS) == {spec.key for spec in PAGES}


@pytest.mark.parametrize("advanced", [False, True], ids=["simple", "advanced"])
def test_no_text_of_a_page_stays_in_english_in_italian(
    make_window: MakeWindow, advanced: bool
) -> None:
    window = window_in(make_window, "it", advanced=advanced)
    english = italian_sources()

    for spec in PAGES:
        left = sorted(texts_of(page_of(window, spec.key)) & english)
        assert not left, (spec.key, left)
    left = sorted(texts_of(window) & english)
    assert not left, ("window", left)


@pytest.mark.parametrize("language", LANGUAGES)
def test_the_runtime_window_names_cards_of_the_language(
    qtbot: QtBot, make_window: MakeWindow, settings_path: Path, language: str
) -> None:
    window = window_in(make_window, language, advanced=True)
    dialog = make_dialog(qtbot, window.worker, settings_path, Answers())
    guide = load_guide(language)

    keys = help_keys(dialog)

    assert keys
    assert not sorted(key for key in keys if key not in guide.cards)
    if language == "it":
        assert not sorted(texts_of(dialog) & italian_sources())
