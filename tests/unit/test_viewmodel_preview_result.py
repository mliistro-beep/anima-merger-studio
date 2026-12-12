"""The words the Preview page shows when a check or an image ends."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.preview_result import (
    check_headline,
    queued_text,
    start_headline,
    written_image,
)


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("generate",), status, exit_code=exit_code)


def test_the_image_is_the_file_given_to_the_command_when_it_is_there(tmp_path: Path) -> None:
    image = tmp_path / "x.png"
    image.write_bytes(b"png")

    assert written_image(image, job(JobStatus.FINISHED)) == image
    assert written_image(tmp_path / "gone.png", job(JobStatus.FINISHED)) is None
    assert written_image(image, job(JobStatus.FAILED, 1)) is None
    assert written_image(image, job(JobStatus.CANCELLED, None)) is None


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "could be made"),
        (job(JobStatus.CANCELLED, None), "cancelled"),
        (job(JobStatus.FAILED, 1), "cannot be made yet"),
        (job(JobStatus.FAILED, 2), "could not run"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in check_headline(snapshot)


def test_the_start_headline(tmp_path: Path) -> None:
    image = tmp_path / "x.png"

    assert str(image) in start_headline(job(JobStatus.FINISHED), image)
    assert "Queue page" in start_headline(job(JobStatus.FINISHED), None)
    assert "cancelled" in start_headline(job(JobStatus.CANCELLED, None), None)
    assert "not made" in start_headline(job(JobStatus.FAILED, 1), None)


def test_the_queued_texts_differ_for_a_check() -> None:
    assert queued_text(check=True) != queued_text(check=False)
