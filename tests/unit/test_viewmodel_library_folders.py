"""The folders of the Library in the Settings page, and the scan job."""

from pathlib import Path

import pytest

from anima_merger.core.errors import AnimaMergerError
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.runtime.settings import load_settings
from anima_merger.viewmodel.library_folders import (
    add_folder,
    remove_folder,
    scan_end_text,
    scan_job,
)


def test_a_folder_is_added_and_removed(tmp_path: Path) -> None:
    settings_path = tmp_path / "settings.json"
    lib = tmp_path / "loras"
    lib.mkdir()

    assert add_folder(settings_path, f"  {lib}/ ").library_dirs == (lib,)
    assert load_settings(settings_path).library_dirs == (lib,)
    assert remove_folder(settings_path, lib).library_dirs == ()


@pytest.mark.parametrize("text", ["", "relative/path", "/no/such/folder"])
def test_a_folder_that_is_not_there_is_refused_with_advice(tmp_path: Path, text: str) -> None:
    with pytest.raises(AnimaMergerError, match="folder"):
        add_folder(tmp_path / "settings.json", text)


def test_the_scan_is_a_job_of_the_library_command() -> None:
    assert scan_job().args == ("library", "scan")


@pytest.mark.parametrize(
    ("status", "lines", "words", "error"),
    [
        (JobStatus.FINISHED, (), "scan is done", False),
        (JobStatus.CANCELLED, (), "stopped", False),
        (JobStatus.FAILED, ("anima-merger: error: broken",), "broken", True),
        (JobStatus.FAILED, (), "Queue", True),
        (JobStatus.FAILED, ("anima-merger: error: first", "  "), "first", True),
    ],
)
def test_the_end_of_a_scan_is_said_in_words(
    status: JobStatus, lines: tuple[str, ...], words: str, error: bool
) -> None:
    job = JobSnapshot(1, "scan", ("library", "scan"), status, exit_code=1, error_lines=lines)
    text, is_error = scan_end_text(job)
    assert words in text and is_error is error


def test_a_scan_cancelled_before_it_started_changed_nothing() -> None:
    job = JobSnapshot(1, "scan", ("library", "scan"), JobStatus.CANCELLED)
    assert scan_end_text(job) == (
        "The scan was cancelled before it started; nothing changed.",
        False,
    )
