"""The cards each page of the window explains, for the user manual (`guide.manual`).

The keys are those of the "?" buttons of each page, in the order they were made (the order of the
form). A "?" whose card follows an inner mode gives the card it was made with, so the shared
fields of the Preview modes are explained once, under the first mode; the Analysis page is read
again in Compare mode, for the cards that only that mode shows (its save buttons).
"""

from collections.abc import Mapping
from types import MappingProxyType

from PySide6.QtWidgets import QWidget

from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.pages import PAGE_KEYS
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.analysis_form import AnalysisMode


def _keys(widget: QWidget) -> tuple[str, ...]:
    return tuple(button.base_key() for button in widget.findChildren(HelpButton))


def _compare_keys(page: AnalysisPage) -> tuple[str, ...]:
    page.fields.set_mode(AnalysisMode.COMPARE)
    try:
        return tuple(button.key() for button in page.findChildren(HelpButton))
    finally:
        page.fields.set_mode(AnalysisMode.FILE)


def page_help_keys(window: MainWindow) -> Mapping[str, tuple[str, ...]]:
    """The keys of the cards of each page of `window`, by page key, each once and in order."""
    pages: dict[str, tuple[str, ...]] = {}
    for key in PAGE_KEYS:
        window.show_page(key)
        page = window.stack.currentWidget()
        if page is None:
            raise LookupError(f"the window has no page {key!r} to read the cards of")
        keys = _keys(page)
        if isinstance(page, AnalysisPage):
            keys += _compare_keys(page)
        pages[key] = tuple(dict.fromkeys(keys))
    return MappingProxyType(pages)
