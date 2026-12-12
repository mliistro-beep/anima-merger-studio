"""Helpers of the Convert page tests: tiny checkpoints and LoRAs, filling the page."""

from pathlib import Path

from anima_merger.core.io import read_header
from anima_merger.core.remap_lora import remap_lora
from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.convert_form import ConvertOperation
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE, write_checkpoint, write_lora

from .helpers import wait_until


def convert_page_of(window: MainWindow) -> ConvertPage:
    window.show_page("convert")
    page = window.stack.currentWidget()
    assert isinstance(page, ConvertPage)
    return page


def settle(page: ConvertPage) -> None:
    """Wait until the file field has read its file and the form check has answered."""
    wait_until(lambda: not page.fields.file.is_reading())
    wait_until(lambda: not page.is_checking_form())


def choose(page: ConvertPage, operation: ConvertOperation) -> None:
    combo = page.fields.operation_combo
    combo.setCurrentIndex(combo.findData(operation.value))
    settle(page)


def fill(page: ConvertPage, source: Path, out: Path, *, precision: str = "fp16") -> None:
    """Choose the file and the output, and a precision every file can take (the synthetic
    checkpoints are bf16, the default of the page, so the default would be refused)."""
    page.fields.file.set_path(str(source))
    page.fields.output.set_path(str(out))
    page.fields.precision_combo.select(precision)
    settle(page)


def make_files(folder: Path) -> dict[str, Path]:
    """One tiny file of each kind the page tells apart."""
    folder.mkdir(exist_ok=True)
    return {
        "ckpt": write_checkpoint(folder / "ckpt.safetensors", blocks=28, prefix=PREFIX_BASE),
        "ckpt-aesthetic": write_checkpoint(
            folder / "ckpt-aesthetic.safetensors", blocks=28, prefix=PREFIX_AESTHETIC
        ),
        "kohya": write_lora(folder / "kohya.safetensors", blocks=28, fmt="kohya"),
        "kohya-te": write_lora(
            folder / "kohya-te.safetensors", blocks=28, fmt="kohya", text_encoder=True
        ),
        "peft": write_lora(folder / "peft.safetensors", blocks=28, fmt="peft"),
        "lora40": write_lora(folder / "lora40.safetensors", blocks=40, fmt="kohya"),
        "lora52": write_lora(folder / "lora52.safetensors", blocks=52, fmt="kohya"),
    }


def remapped(source: Path, blocks: int, name: str) -> Path:
    """A LoRA made by the real remap (it carries the stamp), next to `source`."""
    dest = source.parent / name
    remap_lora(read_header(source), dest, blocks, protected=[])
    return dest
