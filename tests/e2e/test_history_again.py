"""The History page does an entry again: Load into the page hands the model it wrote to the page
of its operation, Resume queues a grid that did not make all its images after a question."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pytestqt.qtbot import QtBot

from anima_merger.history.journal import append_entry
from anima_merger.jobs.events import JobEvent
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.bake_page import BakePage
from anima_merger.ui.history_page import HistoryPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.queue_page import QueuePage
from tests.e2e.test_history_page import history_page, journal, select_rows, wait_idle
from tests.unit.history_helpers import entry

from .conftest import MakeWindow


def opened(
    make_window: MakeWindow, qtbot: QtBot, **kwargs: object
) -> tuple[MainWindow, HistoryPage]:
    window = make_window(**kwargs)
    window.show()
    page = history_page(window)
    wait_idle(qtbot, page)
    return window, page


def page_of_key(window: MainWindow, key: str) -> Any:
    window.show_page(key)
    page = window.stack.currentWidget()
    window.show_page("history")
    return page


def grid_folder(tmp_path: Path, *, made: int, total: int = 3) -> Path:
    folder = tmp_path / "grid_x"
    folder.mkdir()
    cells = [{"number": n, "file": f"cell_{n:02d}.png"} for n in range(1, total + 1)]
    (folder / "grid.json").write_text(json.dumps({"definition": {}, "cells": cells}))
    for number in range(1, made + 1):
        (folder / f"cell_{number:02d}.png").write_bytes(b"png")
    return folder


def grid_entry(tmp_path: Path, folder: Path, command: str = "grid") -> Any:
    return entry(
        1,
        command=command,
        args=(command, "--model", "/m/a.safetensors", f"--out={folder}"),
        cwd=tmp_path,
        outcome="cancelled",
        exit_code=130,
        outputs=(),
        sources=(),
    )


def recording_run(seen: list[JobSpec]) -> Callable[..., JobResult]:
    def run(
        spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
    ) -> JobResult:
        seen.append(spec)
        return JobResult(JobOutcome.FINISHED, 0, ())

    return run


# -- Load into the page ----------------------------------------------------------------------


def test_a_merge_is_loaded_into_the_merge_page(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    model = tmp_path / "out.safetensors"
    model.write_bytes(b"x")
    append_entry(journal(tmp_path), entry(1, outputs=({"path": model},)))
    window, page = opened(make_window, qtbot)
    merge = page_of_key(window, "merge")
    assert isinstance(merge, MergePage)
    loaded: list[str] = []
    merge.load_recipe = loaded.append  # type: ignore[method-assign,assignment]
    select_rows(qtbot, page, 0)

    assert page.detail.load_button.isVisible()
    page.detail.load_button.click()

    assert loaded == [str(model)]
    assert window.stack.currentWidget() is merge


def test_a_page_reading_a_recipe_is_not_changed(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    model = tmp_path / "baked.safetensors"
    model.write_bytes(b"x")
    baked = entry(1, command="bake", args=("bake",), outputs=({"path": model},))
    append_entry(journal(tmp_path), baked)
    window, page = opened(make_window, qtbot)
    bake = page_of_key(window, "bake")
    assert isinstance(bake, BakePage)
    bake.recipe.is_loading = lambda: True  # type: ignore[method-assign]
    loaded: list[str] = []
    bake.load_recipe = loaded.append  # type: ignore[method-assign,assignment]
    select_rows(qtbot, page, 0)

    page.detail.load_button.click()

    assert loaded == []
    assert window.stack.currentWidget() is page
    assert "reading a recipe already" in page.message_label.text()


def test_a_model_that_is_gone_cannot_be_loaded(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    append_entry(journal(tmp_path), entry(1, outputs=({"path": tmp_path / "gone.safetensors"},)))
    _window, page = opened(make_window, qtbot)
    select_rows(qtbot, page, 0)

    assert page.detail.load_button.isVisible()
    assert not page.detail.load_button.isEnabled()
    assert "nothing to load" in page.detail.load_button.toolTip()
    assert not page.detail.resume_button.isVisible()


# -- Resume -----------------------------------------------------------------------------------


def test_a_grid_with_missing_images_is_queued_again_after_a_question(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    folder = grid_folder(tmp_path, made=1)
    made = grid_entry(tmp_path, folder)
    append_entry(journal(tmp_path), made)
    seen: list[JobSpec] = []
    window, page = opened(make_window, qtbot, run=recording_run(seen))
    questions: list[str] = []

    def confirm(text: str) -> bool:
        questions.append(text)
        return True

    page.confirm = confirm
    select_rows(qtbot, page, 0)

    assert not page.detail.load_button.isVisible()
    assert page.detail.resume_button.text() == "Resume the grid"
    page.detail.resume_button.click()

    assert "2 of its 3" in questions[0]
    qtbot.waitUntil(lambda: bool(seen), timeout=10_000)
    assert (seen[0].args, seen[0].cwd) == (made.args, tmp_path)
    assert isinstance(window.stack.currentWidget(), QueuePage)


def test_a_resume_declined_queues_nothing(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    append_entry(journal(tmp_path), grid_entry(tmp_path, grid_folder(tmp_path, made=0), "blocks"))
    seen: list[JobSpec] = []
    window, page = opened(make_window, qtbot, run=recording_run(seen))
    page.confirm = lambda _text: False
    select_rows(qtbot, page, 0)

    assert page.detail.resume_button.text() == "Resume the analysis"
    page.detail.resume_button.click()

    assert window.worker.queue.snapshots() == ()
    assert window.stack.currentWidget() is page


def test_a_complete_grid_says_why_it_is_not_resumed(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    append_entry(journal(tmp_path), grid_entry(tmp_path, grid_folder(tmp_path, made=3)))
    _window, page = opened(make_window, qtbot)
    select_rows(qtbot, page, 0)

    assert page.detail.resume_button.isVisible()
    assert not page.detail.resume_button.isEnabled()
    assert "nothing to resume" in page.detail.resume_button.toolTip()


def test_a_run_queued_is_not_queued_twice(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    append_entry(journal(tmp_path), grid_entry(tmp_path, grid_folder(tmp_path, made=1)))
    seen: list[JobSpec] = []
    window, page = opened(make_window, qtbot, run=recording_run(seen))
    page.confirm = lambda _text: True
    select_rows(qtbot, page, 0)

    page.detail.resume_button.click()

    assert not page.detail.resume_button.isEnabled()
    assert "Queue" in page.detail.resume_button.toolTip()


def test_a_resume_when_the_app_is_closing_says_why(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    append_entry(journal(tmp_path), grid_entry(tmp_path, grid_folder(tmp_path, made=1)))
    window, page = opened(make_window, qtbot)
    page.confirm = lambda _text: True
    select_rows(qtbot, page, 0)
    assert window.worker.shutdown()

    page.detail.resume_button.click()

    assert "could not be queued" in page.message_label.text()
    assert window.stack.currentWidget() is page
