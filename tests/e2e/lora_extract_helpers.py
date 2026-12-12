"""Helpers of the Extract LoRA page tests: two tiny checkpoints, filling the page."""

from pathlib import Path

from anima_merger.ui.lora_extract_page import LoraExtractPage
from anima_merger.ui.main_window import MainWindow
from tests.unit.lora_extract_helpers import pair

from .helpers import wait_until


def lora_extract_page_of(window: MainWindow) -> LoraExtractPage:
    window.show_page("extract")
    page = window.stack.currentWidget()
    assert isinstance(page, LoraExtractPage)
    return page


def settle(page: LoraExtractPage) -> None:
    """Wait until both checkpoint fields have read their files and the form check answered."""
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers()))
    wait_until(lambda: not page.is_checking_form())


def fill(page: LoraExtractPage, base: Path, tuned: Path, out: Path, rank: str = "") -> None:
    """The two checkpoints, a rank and the output."""
    page.fields.base.set_path(str(base))
    page.fields.tuned.set_path(str(tuned))
    page.fields.rank_edit.setText(rank)
    page.fields.output.set_path(str(out))
    settle(page)


def make_pair(folder: Path) -> tuple[Path, Path]:
    """A base checkpoint and a tuned copy of it with a difference in every module."""
    folder.mkdir(exist_ok=True)
    return pair(folder)
