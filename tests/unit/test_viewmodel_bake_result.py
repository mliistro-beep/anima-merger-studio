"""The words the Bake page shows when a check or a bake ends."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.bake_result import check_headline, start_headline, text_encoder_text


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("bake",), status, exit_code=exit_code, error_lines=())


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "passed"),
        (job(JobStatus.FAILED, 1), "bake would not start"),
        (job(JobStatus.FAILED, 2), "could not run"),
        (job(JobStatus.FAILED, None), "could not run"),
        (job(JobStatus.CANCELLED, 130), "cancelled"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in check_headline(snapshot)


def test_the_bake_headline_gives_the_file_or_what_to_do() -> None:
    done = start_headline(job(JobStatus.FINISHED), Path("/o/x.safetensors"))
    with_te = start_headline(
        job(JobStatus.FINISHED), Path("/o/x.safetensors"), "Text encoder files written: /t/a"
    )
    failed = start_headline(job(JobStatus.FAILED, 1), None)
    cancelled = start_headline(job(JobStatus.CANCELLED, 130), None)

    assert done == "The bake finished. File written: /o/x.safetensors"
    assert with_te.endswith(". Text encoder files written: /t/a")
    assert "failed" in failed and "Queue" in failed
    assert "cancelled" in cancelled and "no checkpoint" in cancelled
    assert "Queue page" in start_headline(job(JobStatus.FINISHED), None)


def test_a_text_encoder_file_is_named_only_when_it_is_there(tmp_path: Path) -> None:
    there = tmp_path / "a-te.safetensors"
    there.write_bytes(b"x")
    lines = [
        "Written: /o/x.safetensors (1 B)",
        f"Text encoder part saved: {there}",
        "Text encoder part left out: b.safetensors (4 modules)",
        f"Text encoder part saved: {tmp_path / 'not-there-te.safetensors'}",
    ]

    text = text_encoder_text(lines)

    assert text == (
        f"Text encoder files written: {there}. "
        "1 text encoder file was written: see the log in the Queue page for the name"
    )
    assert "not-there" not in text


def test_several_unnamed_files_are_counted_and_none_gives_nothing(tmp_path: Path) -> None:
    lines = [f"Text encoder part saved: {tmp_path / n}" for n in ("x", "y")]

    assert text_encoder_text(lines) == (
        "2 text encoder files were written: see the log in the Queue page for the names"
    )
    assert text_encoder_text(["Written: /o (1 B)"]) == "" and text_encoder_text([]) == ""
