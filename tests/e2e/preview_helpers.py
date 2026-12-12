"""Helpers of the Preview page tests: a child that stands in for `generate`, tiny model files.

The child speaks the `--events` protocol like the real command and never loads torch: with
`--check` it prints a summary line, else it reports a few steps, writes a real 1x1 PNG (at
`--out`, or in the folder it is given) and prints the `Image written:` line of `generate`.
"""

import json
import struct
import zlib
from collections.abc import Sequence
from pathlib import Path

from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.preview_page import PreviewPage
from tests.unit.bake_helpers import make_checkpoint, make_lora

from . import fakes
from .helpers import wait_until


def _png_1x1() -> bytes:
    """A valid PNG of one red pixel, built here so that its checksums are right."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1, 8 bits, RGB
    pixels = zlib.compress(b"\x00\xff\x00\x00")  # filter 0, then one red pixel
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixels) + chunk(b"IEND", b"")
    )


PNG_1X1 = _png_1x1()

_CHILD = """
args = sys.argv[1:]
options = dict(arg.split("=", 1) for arg in args if arg.startswith("--") and "=" in arg)
if "--check" in args:
    ev(type="line", stream="out", text="Checkpoint: base.safetensors (anima-preview, 28 blocks)")
    ev(type="exit", code=0)
    sys.exit(0)
seed = options.get("--seed", "42")
out = options.get("--out") or os.path.join(FOLDER, "base_s" + seed + ".png")
for step in range(1, STEPS + 1):
    ev(type="progress", phase="Generating", done=step, total=STEPS, unit="items")
    time.sleep(DELAY)
with open(out, "wb") as image:
    image.write(PNG)
ev(type="line", stream="out", text="Image written: " + out + " (1 KB)")
ev(type="exit", code=0)
"""


def generate_child(folder: Path, *, steps: int = 3, delay: float = 0.05) -> object:
    """The `run` of the worker: the fake `generate`, writing its images in `folder`."""
    header = (
        f"FOLDER = {str(folder)!r}\nSTEPS = {steps}\nDELAY = {delay}\n"
        f"PNG = bytes.fromhex({PNG_1X1.hex()!r})\n"
    )
    return fakes.run_script(fakes.PREAMBLE + header + _CHILD)


def preview_page_of(window: MainWindow) -> PreviewPage:
    window.show_page("preview")
    page = window.stack.currentWidget()
    assert isinstance(page, PreviewPage)
    return page


def settle(page: PreviewPage) -> None:
    """Wait until every file is read, the trigger words are looked for and the form is checked."""
    wait_until(lambda: not page.fields.is_reading())
    rows = page.fields.lora_list.row_widgets()
    wait_until(lambda: not any(row.is_suggesting() for row in rows))
    wait_until(lambda: not page.is_checking_form())
    wait_until(lambda: not page.is_reading_readiness())


def wait_job(page: PreviewPage) -> None:
    wait_until(lambda: not page.tracker.is_busy())
    settle(page)


def tags_metadata(trigger: str) -> dict[str, str]:
    """Training metadata whose folder name makes `trigger` a likely trigger word."""
    tags = {f"10_{trigger}": {trigger: 10, "solo": 10, "smile": 2}}
    return {"ss_tag_frequency": json.dumps(tags)}


def make_trigger_lora(folder: Path, name: str, trigger: str) -> Path:
    return make_lora(folder, name, metadata=tags_metadata(trigger))


def make_files(folder: Path) -> tuple[Path, Path]:
    """A checkpoint and a LoRA of 28 blocks with the trigger word `acl` in its metadata."""
    folder.mkdir(exist_ok=True)
    checkpoint = make_checkpoint(folder, "base.safetensors")
    lora = make_lora(folder, "acl.safetensors", metadata=tags_metadata("acl"))
    return checkpoint, lora


def fill(page: PreviewPage, checkpoint: Path, prompt: str, loras: Sequence[Path] = ()) -> None:
    """The form as a user fills it: each LoRA picked in a new row (so its words are proposed)."""
    fields = page.fields
    fields.checkpoint.set_path(str(checkpoint))
    fields.prompt_edit.setPlainText(prompt)
    fields.lora_list.set_rows([])
    for lora in loras:
        fields.lora_list.add_row()
        fields.lora_list.row_widgets()[-1].picker.set_path(str(lora))
    settle(page)


def out_of(args: Sequence[str]) -> Path:
    """The image file the page gave the command."""
    (out,) = [arg.removeprefix("--out=") for arg in args if arg.startswith("--out=")]
    return Path(out)
