"""The words the Resize LoRA page shows when a check or a resize ends."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.lora_resize_result import (
    check_headline,
    start_headline,
    table_asked,
    written_file,
)

PLAIN = ("lora-resize", "--out=/o/x.safetensors", "--rank=8", "--", "/i/a.safetensors")
WITH_TABLE = ("lora-resize", "--out=/o/x.safetensors", "--csv=/o/t.csv", "--rank=8", "--", "/i")


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("lora-resize",), status, exit_code=exit_code, error_lines=())


def test_the_table_is_asked_for_only_with_its_option() -> None:
    assert not table_asked(PLAIN) and table_asked(WITH_TABLE)
    assert not table_asked(("lora-resize", "--", "/i/--csv=x.csv"))  # a file after --
    assert not table_asked(("lora-resize", "--out=/o/x.safetensors"))  # no LoRA given yet


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "passed. No LoRA was written"),
        (job(JobStatus.FAILED, 1), "LoRA resize would not start"),
        (job(JobStatus.FAILED, 2), "could not run"),
        (job(JobStatus.FAILED, None), "could not run"),
        (job(JobStatus.CANCELLED, 130), "cancelled"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in check_headline(snapshot)


def test_a_check_never_speaks_of_a_table() -> None:
    for snapshot in (job(JobStatus.FINISHED), job(JobStatus.FAILED, 1), job(JobStatus.CANCELLED)):
        assert "table" not in check_headline(snapshot)


def test_the_start_headline_gives_the_file_or_what_to_do() -> None:
    done = start_headline(job(JobStatus.FINISHED), Path("/o/x.safetensors"), PLAIN)
    failed = start_headline(job(JobStatus.FAILED, 1), None, PLAIN)
    cancelled = start_headline(job(JobStatus.CANCELLED, 130), None, PLAIN)

    assert done == "The LoRA resize finished. File written: /o/x.safetensors"
    assert "failed" in failed and "Queue" in failed and ".partial" in failed
    assert "cancelled" in cancelled and "no LoRA was kept" in cancelled
    assert "Queue page" in start_headline(job(JobStatus.FINISHED), None, PLAIN)


def test_a_lora_written_but_not_its_table_is_told_with_the_file() -> None:
    text = start_headline(job(JobStatus.FAILED, 1), Path("/o/x.safetensors"), WITH_TABLE)

    assert text == (
        "The LoRA was written at /o/x.safetensors and is complete and usable, but the table "
        "could not be written. Open the Queue page and read the last lines of the log to see why."
    )


def test_a_failure_with_a_table_asked_but_no_file_is_a_plain_failure() -> None:
    text = start_headline(job(JobStatus.FAILED, 1), None, WITH_TABLE)

    assert "failed" in text and "table could not be written" not in text


def test_the_written_file_is_the_target_confirmed_on_disk(tmp_path: Path) -> None:
    target = tmp_path / "x.safetensors"
    assert written_file(target, (), job(JobStatus.FINISHED)) is None  # not on disk
    target.write_bytes(b"x")

    assert written_file(target, (), job(JobStatus.FINISHED)) == target
    assert written_file(target, (), job(JobStatus.CANCELLED, 130)) is None
    assert written_file(target, (), job(JobStatus.FAILED, 2)) is None


def test_a_published_lora_survives_a_failed_table(tmp_path: Path) -> None:
    target = tmp_path / "x.safetensors"
    target.write_bytes(b"x")
    lines = (f"Written: {target} (1 B)", "Ranks before: min 4")

    assert written_file(target, lines, job(JobStatus.FAILED, 1)) == target
    assert written_file(target, ("Ranks before: min 4",), job(JobStatus.FAILED, 1)) is None
    assert written_file(target, lines, job(JobStatus.FAILED, 2)) is None
    other = (f"Written: {tmp_path / 'y.safetensors'} (1 B)",)
    assert written_file(target, other, job(JobStatus.FAILED, 1)) is None
