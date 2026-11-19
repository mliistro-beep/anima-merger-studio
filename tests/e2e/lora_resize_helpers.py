"""Helpers of the Resize LoRA page tests: a tiny LoRA, filling the page."""

from pathlib import Path

from anima_merger.ui.lora_resize_page import LoraResizePage
from anima_merger.ui.main_window import MainWindow
from tests.unit.lora_merge_helpers import make_lora

from .helpers import wait_until


def lora_resize_page_of(window: MainWindow) -> LoraResizePage:
    window.show_page("lora-resize")
    page = window.stack.currentWidget()
    assert isinstance(page, LoraResizePage)
    return page


def settle(page: LoraResizePage) -> None:
    """Wait until the LoRA field has read its file and the form check has answered."""
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers()))
    wait_until(lambda: not page.is_checking_form())


def fill(page: LoraResizePage, lora: Path, out: Path, rank: str = "1") -> None:
    """The LoRA, a rank and the output."""
    page.fields.lora.set_path(str(lora))
    page.fields.rank_edit.setText(rank)
    page.fields.output.set_path(str(out))
    settle(page)


def make_source(folder: Path, **options: object) -> Path:
    folder.mkdir(exist_ok=True)
    return make_lora(folder, "style.safetensors", rank=4, seed=3, **options)  # type: ignore[arg-type]
