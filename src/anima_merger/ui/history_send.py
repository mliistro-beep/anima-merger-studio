"""A model written by an operation of the History loaded back into the page of that operation.

The window calls `load_into_page` with the page and its title; the page reads the recipe of the
file as with its Load recipe... button (no question: nothing runs, and the form shows what was
loaded and checks the files and their hashes), and is shown. A page that is reading a recipe
already is not changed: the answer says to wait. Returns "" when done, else why nothing was
changed.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtWidgets import QWidget

from anima_merger.i18n import t
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.operation_page import OperationPage


def load_into_page(page: QWidget | None, title: str, show: Callable[[], None], path: Path) -> str:
    """Load the recipe of `path` into `page` (titled `title`) and `show` it."""
    if not isinstance(page, MergePage | OperationPage):
        return t("This window has no {page} page.", page=title)
    if page.recipe.is_loading():
        return t(
            "The {page} page is reading a recipe already. Wait until it is in the form, then "
            "press Load into the page again.",
            page=title,
        )
    page.load_recipe(str(path))
    show()
    return ""
