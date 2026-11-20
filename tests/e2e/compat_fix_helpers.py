"""Helpers of the Fix conflict page tests: two tiny LoRAs, filling the page."""

from pathlib import Path

from anima_merger.ui.compat_fix_page import CompatFixPage
from anima_merger.ui.main_window import MainWindow
from tests.unit.compat_fix_helpers import two_loras

from .helpers import wait_until


def compat_fix_page_of(window: MainWindow) -> CompatFixPage:
    window.show_page("compat-fix")
    page = window.stack.currentWidget()
    assert isinstance(page, CompatFixPage)
    return page


def settle(page: CompatFixPage) -> None:
    """Wait until the LoRA fields have read their files and the form check has answered."""
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers()))
    wait_until(lambda: not page.is_checking_form())


def fill(page: CompatFixPage, reference: Path, fix: Path, out: Path) -> None:
    """The two LoRAs and the output."""
    page.fields.reference.set_path(str(reference))
    page.fields.fix.set_path(str(fix))
    page.fields.output.set_path(str(out))
    settle(page)


def make_pair(folder: Path) -> tuple[Path, Path]:
    folder.mkdir(exist_ok=True)
    return two_loras(folder)
