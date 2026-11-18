"""Helpers of the Merge LoRA page tests: tiny LoRAs, filling the page."""

from pathlib import Path

from anima_merger.ui.lora_merge_page import LoraMergePage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.lora_list import LoraRow
from anima_merger.viewmodel.bake_form import BakeLoraRow
from tests.unit.lora_merge_helpers import make_lora

from .helpers import wait_until


def lora_merge_page_of(window: MainWindow) -> LoraMergePage:
    window.show_page("lora-merge")
    page = window.stack.currentWidget()
    assert isinstance(page, LoraMergePage)
    return page


def settle(page: LoraMergePage) -> None:
    """Wait until every LoRA field has read its file and the form check has answered."""
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers()))
    wait_until(lambda: not page.is_checking_form())


def rows_of_lora_merge(page: LoraMergePage) -> list[LoraRow]:
    return rows_of(page)


def rows_of(page: LoraMergePage) -> list[LoraRow]:
    return list(page.fields.lora_list.row_widgets())


def fill(page: LoraMergePage, loras: list[Path], out: Path) -> None:
    """One row per LoRA and the output."""
    page.fields.lora_list.set_rows([BakeLoraRow(str(lora)) for lora in loras])
    page.fields.output.set_path(str(out))
    settle(page)


def make_files(folder: Path, count: int = 2) -> list[Path]:
    folder.mkdir(exist_ok=True)
    return [make_lora(folder, f"lora{n}.safetensors", seed=n + 1) for n in range(1, count + 1)]
