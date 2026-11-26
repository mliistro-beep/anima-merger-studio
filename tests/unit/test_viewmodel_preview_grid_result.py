"""The words the Preview page shows when a grid check or a grid ends, and its sheets."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.preview.grid_axes import Axis
from anima_merger.viewmodel.preview_grid_result import (
    can_resume,
    grid_check_headline,
    grid_queued_text,
    grid_sheets,
    grid_start_headline,
)

X = Axis("x", "seed", ("1", "2"))
Y = Axis("y", "cfg", ("4", "6"))
Z = Axis("z", "sampler", ("er_sde", "euler"))


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("grid",), status, exit_code=exit_code)


def test_one_sheet_without_z_and_one_per_z_value(tmp_path: Path) -> None:
    (tmp_path / "sheet.jpg").write_bytes(b"jpg")
    (tmp_path / "sheet_z01.jpg").write_bytes(b"jpg")

    assert grid_sheets(tmp_path, (X, Y)) == (tmp_path / "sheet.jpg",)
    assert grid_sheets(tmp_path, (X, Y, Z)) == (tmp_path / "sheet_z01.jpg",)  # z2 is missing
    assert grid_sheets(tmp_path / "gone", (X,)) == ()


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "could be made"),
        (job(JobStatus.CANCELLED, None), "cancelled"),
        (job(JobStatus.FAILED, 1), "problems below"),
        (job(JobStatus.FAILED, 2), "could not run"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in grid_check_headline(snapshot)


def test_the_start_headline(tmp_path: Path) -> None:
    sheet = tmp_path / "sheet.jpg"

    def headline(snapshot: JobSnapshot, sheets: tuple[Path, ...], resumable: bool) -> str:
        return grid_start_headline(snapshot, tmp_path, sheets, resumable=resumable)

    assert str(tmp_path) in headline(job(JobStatus.FINISHED), (sheet,), False)
    assert "sheet" in headline(job(JobStatus.FINISHED), (), True)
    assert "Resume" in headline(job(JobStatus.CANCELLED, 130), (), True)
    assert "Resume" in headline(job(JobStatus.FAILED, 1), (), True)


def test_a_grid_that_stopped_before_its_folder_was_made_does_not_promise_resume(
    tmp_path: Path,
) -> None:
    cancelled = grid_start_headline(job(JobStatus.CANCELLED, 130), tmp_path, (), resumable=False)
    failed = grid_start_headline(job(JobStatus.FAILED, 1), tmp_path, (), resumable=False)

    assert "Resume" not in cancelled and "Start" in cancelled
    assert "Resume" not in failed and "Start" in failed


def test_a_grid_can_be_resumed_when_it_did_not_end_and_its_folder_is_there(
    tmp_path: Path,
) -> None:
    (tmp_path / "grid.json").write_text("{}")

    assert can_resume(job(JobStatus.CANCELLED, 130), tmp_path, ())
    assert can_resume(job(JobStatus.FAILED, 1), tmp_path, ())
    assert can_resume(job(JobStatus.FINISHED), tmp_path, ())  # the sheet is missing
    assert not can_resume(job(JobStatus.FINISHED), tmp_path, (tmp_path / "sheet.jpg",))
    assert not can_resume(job(JobStatus.FAILED, 1), tmp_path / "never-made", ())


def test_the_queued_texts_say_the_number_of_images() -> None:
    assert "few seconds" in grid_queued_text(check=True, cells=4)
    assert "12" in grid_queued_text(check=False, cells=12)
