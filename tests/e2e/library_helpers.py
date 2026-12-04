"""Helpers of the Library page tests: a child that runs the real `library` command, tiny LoRA
trainings with the real Anima layout, and the page and Settings of a window."""

import sys
from collections.abc import Callable
from pathlib import Path

from pytestqt.qtbot import QtBot

from anima_merger.jobs.events import JobEvent
from anima_merger.jobs.runner import JobResult, run_command
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.library_page import LibraryPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.settings_page import SettingsPage
from tests.unit.library_helpers import make_epoch

_CHILD = """
import sys
from anima_merger.cli import main
sys.exit(main(["--events", *sys.argv[1:]]))
"""


def run_library(
    spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
) -> JobResult:
    """The `run` of the worker: the real command in a child, with the environment of the test."""
    command = [sys.executable, "-c", _CHILD, *spec.args]
    return run_command(command, on_event=on_event, cancel=cancel, grace_s=3.0, drain_s=0.3)


def loras(root: Path) -> Path:
    """Two trainings: `acl` with two epochs, `ink` with one."""
    lib = root / "loras"
    make_epoch(lib / "acl", "acl", 1)
    make_epoch(lib / "acl", "acl", 2, final=True)
    make_epoch(lib / "ink", "ink", 1, final=True)
    return lib


def library_page(window: MainWindow) -> LibraryPage:
    window.show_page("library")
    page = window.stack.currentWidget()
    assert isinstance(page, LibraryPage)
    return page


def settings_page(window: MainWindow) -> SettingsPage:
    page = window._pages["settings"]
    assert isinstance(page, SettingsPage)
    return page


def wait_idle(qtbot: QtBot, page: LibraryPage) -> None:
    """Until no scan, read or write of the page runs."""
    qtbot.waitUntil(
        lambda: (
            not page.is_scanning()
            and not page._reader.is_running()
            and not page._writer.is_running()
        ),
        timeout=60_000,
    )


def names(page: LibraryPage) -> list[str]:
    items = (page.table.item(row, 0) for row in range(page.table.rowCount()))
    return [item.text() if item is not None else "" for item in items]


def select(page: LibraryPage, name: str) -> None:
    page.table.selectRow(names(page).index(name))
