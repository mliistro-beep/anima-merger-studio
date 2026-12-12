"""Helpers of the Runtime and models window tests: a tiny catalog, a child that runs the real
`models` command with it, and the window built with questions the test answers.

The real models are 1.2 GB and 254 MB: the tests use two files of a few bytes with the published
names, and a child that puts them in the catalog before it runs `anima-merger --events models
...`, so linking and verifying are the real code. A download is never real: its child only
reports progress (the tests never touch the network).
"""

import hashlib
import sys
from collections.abc import Callable
from dataclasses import astuple
from pathlib import Path

from pytestqt.qtbot import QtBot

from anima_merger.bootstrap.hardware import Gpu, Hardware
from anima_merger.jobs.events import JobEvent
from anima_merger.jobs.runner import JobResult, run_command
from anima_merger.jobs.spec import JobSpec
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.ui.job_worker import JobWorker
from anima_merger.ui.runtime_dialog import RuntimeDialog
from anima_merger.viewmodel.runtime_state import Probes, read_runtime

TE_BYTES = b"tiny text encoder"
VAE_BYTES = b"tiny vae bytes"
TINY_TE = CatalogModel(
    "text_encoder",
    "Text encoder",
    "qwen_3_06b_base.safetensors",
    len(TE_BYTES),
    hashlib.sha256(TE_BYTES).hexdigest(),
)
TINY_VAE = CatalogModel(
    "vae",
    "VAE",
    "qwen_image_vae.safetensors",
    len(VAE_BYTES),
    hashlib.sha256(VAE_BYTES).hexdigest(),
)
TINY_CATALOG = (TINY_TE, TINY_VAE)

_CHILD = f"""
import sys
from anima_merger.runtime import model_catalog
from anima_merger.runtime.model_catalog import CatalogModel
model_catalog.CATALOG = (
    CatalogModel(*{astuple(TINY_TE)!r}),
    CatalogModel(*{astuple(TINY_VAE)!r}),
)
from anima_merger.cli import main
sys.exit(main(["--events", *sys.argv[1:]]))
"""

# A download that reports bytes for about a minute; it never opens a connection.
_DOWNLOAD = """
import json, sys, time
def ev(**fields):
    print(json.dumps({"v": 1, **fields}), flush=True)
for i in range(600):
    ev(type="progress", phase="Downloading vae", done=i * 1000, total=600_000, unit="bytes")
    time.sleep(0.1)
ev(type="exit", code=0)
"""


def run_models(
    spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
) -> JobResult:
    """The `run` of the worker: the real `models` command on the tiny catalog, except download."""
    script = _DOWNLOAD if spec.args[:2] == ("models", "download") else _CHILD
    command = [sys.executable, "-I", "-c", script, *spec.args]
    return run_command(command, on_event=on_event, cancel=cancel, grace_s=3.0, drain_s=0.3)


def model_file(folder: Path, model: CatalogModel, content: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / model.filename
    path.write_bytes(content)
    return path


def krita_folder(tmp_path: Path) -> Path:
    """The model folder of Krita AI Diffusion under the XDG_DATA_HOME of the tests."""
    return tmp_path / "data" / "krita" / "ai_diffusion" / "server" / "models"


CARD = Hardware((Gpu(0, "Card", 12288),), 10**11)
PROBES = Probes(lambda: "/usr/bin/python3", lambda: "/usr/bin/git", lambda _folder: CARD)


class Answers:
    """What the test answers to the questions of the window, and what it was asked."""

    def __init__(self) -> None:
        self.file = ""
        self.confirm = True
        self.asked: list[str] = []

    def choose(self, title: str) -> str:
        self.asked.append(title)
        return self.file

    def yes_or_no(self, text: str) -> bool:
        self.asked.append(text)
        return self.confirm


def make_dialog(
    qtbot: QtBot, worker: JobWorker, settings_path: Path, answers: Answers
) -> RuntimeDialog:
    dialog = RuntimeDialog(
        worker,
        settings_path,
        lambda: "en",
        read=lambda: read_runtime(
            settings_path, sys.platform, _environ(), Path.home(), PROBES, TINY_CATALOG
        ),
        choose_file=answers.choose,
        confirm=answers.yes_or_no,
        catalog=TINY_CATALOG,
    )
    qtbot.addWidget(dialog)
    dialog.show()
    wait_read(qtbot, dialog)
    return dialog


def _environ() -> dict[str, str]:
    import os

    return dict(os.environ)


def wait_read(qtbot: QtBot, dialog: RuntimeDialog) -> None:
    qtbot.waitUntil(lambda: not dialog._reader.is_running(), timeout=10_000)


def wait_job(qtbot: QtBot, dialog: RuntimeDialog) -> None:
    qtbot.waitUntil(lambda: not dialog.is_busy(), timeout=30_000)
    wait_read(qtbot, dialog)
