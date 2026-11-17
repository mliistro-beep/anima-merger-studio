"""Helpers of the Bake page tests: tiny checkpoints and LoRAs, filling the page."""

from pathlib import Path

from anima_merger.ui.bake_page import BakePage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.lora_list import LoraRow
from anima_merger.viewmodel.bake_form import BakeLoraRow
from tests.unit.bake_helpers import make_checkpoint, make_lora

from .helpers import wait_until


def bake_page_of(window: MainWindow) -> BakePage:
    window.show_page("bake")
    page = window.stack.currentWidget()
    assert isinstance(page, BakePage)
    return page


def settle(page: BakePage) -> None:
    """Wait until every file field has read its file and the form check has answered."""
    wait_until(lambda: not any(p.is_reading() for p in page.fields.pickers()))
    wait_until(lambda: not page.is_checking_form())


def rows_of(page: BakePage) -> list[LoraRow]:
    return list(page.fields.lora_list.row_widgets())


def fill(page: BakePage, checkpoint: Path, loras: list[Path], out: Path) -> None:
    """Choose the checkpoint, one row per LoRA and the output."""
    fields = page.fields
    fields.checkpoint.set_path(str(checkpoint))
    fields.lora_list.set_rows([BakeLoraRow(str(lora)) for lora in loras])
    fields.output.set_path(str(out))
    settle(page)


def make_files(folder: Path, loras: int = 2) -> tuple[Path, list[Path]]:
    folder.mkdir(exist_ok=True)
    checkpoint = make_checkpoint(folder, "base.safetensors")
    return checkpoint, [
        make_lora(folder, f"lora{n}.safetensors", seed=n + 1) for n in range(1, loras + 1)
    ]
