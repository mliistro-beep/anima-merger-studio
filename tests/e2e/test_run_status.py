"""The line next to the run buttons that says why they are off (M4.10g, idea 1).

The list of what to fix sits on the left under the fields and the buttons on the far right: the
line next to the buttons gives the reason in a few words. One page of each kind that switches its
buttons in its own way: the shared operation page (Bake), Merge, Convert, Preview, Compatibility
and Analysis.
"""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QLabel, QWidget

from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.main_window import MainWindow

from .convert_helpers import convert_page_of, fill, make_files
from .helpers import wait_until

PAGES = ("bake", "merge", "convert", "preview", "compatibility", "analysis")


def shown(window: MainWindow, key: str) -> QWidget:
    window.show_page(key)
    page = window.stack.currentWidget()
    assert page is not None
    wait_until(lambda: not page.is_checking_form())  # type: ignore[attr-defined]
    return page


def problems_listed(page: QWidget) -> int:
    todo: QLabel = page.todo_label  # type: ignore[attr-defined]
    return sum(1 for line in todo.text().splitlines() if line.startswith("- "))


@pytest.mark.parametrize("key", PAGES)
def test_a_new_page_says_next_to_the_buttons_how_many_things_to_fix(
    window: MainWindow, key: str
) -> None:
    page = shown(window, key)
    status: QLabel = page.run_status  # type: ignore[attr-defined]
    count = problems_listed(page)

    assert count >= 1
    noun = "thing" if count == 1 else "things"
    assert status.text() == f"First fix {count} {noun}, listed above."
    assert status.isVisibleTo(page)


def test_the_line_goes_away_once_the_form_is_ready(window: MainWindow, tmp_path: Path) -> None:
    page: ConvertPage = convert_page_of(window)
    files = make_files(tmp_path / "models")

    fill(page, files["ckpt"], tmp_path / "converted.safetensors")

    assert page.start_button.isEnabled()
    assert page.run_status.text() == ""
    assert not page.run_status.isVisibleTo(page)


def test_the_line_follows_the_form_when_a_problem_comes_back(
    window: MainWindow, tmp_path: Path
) -> None:
    page: ConvertPage = convert_page_of(window)
    files = make_files(tmp_path / "models")
    fill(page, files["ckpt"], tmp_path / "converted.safetensors")

    page.fields.output.set_path("")
    wait_until(lambda: not page.is_checking_form())

    assert page.run_status.text() == "First fix 1 thing, listed above."
    assert page.run_status.isVisibleTo(page)


def test_a_running_job_of_the_page_is_said(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    page: ConvertPage = convert_page_of(window)
    wait_until(lambda: not page.is_checking_form())
    monkeypatch.setattr(page.tracker, "is_busy", lambda: True)

    page._refresh()

    assert page.run_status.text() == "A job of this page is running."


def test_another_reason_is_said_as_the_page_gives_it(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    page: ConvertPage = convert_page_of(window)
    wait_until(lambda: not page.is_checking_form())
    monkeypatch.setattr(page.fields.file, "is_reading", lambda: True)

    page._refresh()

    assert page.run_status.text() == "The file is being read. Wait a moment."


def test_only_the_problems_of_the_form_are_counted(window: MainWindow) -> None:
    page: ConvertPage = convert_page_of(window)
    wait_until(lambda: not page.is_checking_form())
    gate = page.gate

    assert gate.problems_behind(gate.blocker()) == problems_listed(page) >= 1
    assert gate.problems_behind(None) == 0
    assert gate.problems_behind("The file is being read. Wait a moment.") == 0


def test_the_line_is_hidden_while_a_check_of_the_compatibility_page_runs(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = shown(window, "compatibility")
    assert page.run_status.isVisibleTo(page)  # type: ignore[attr-defined]
    monkeypatch.setattr(page, "is_running", lambda: True)

    page._refresh()  # type: ignore[attr-defined]

    assert not page.run_status.isVisibleTo(page)  # type: ignore[attr-defined]
