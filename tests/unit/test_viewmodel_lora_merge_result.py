"""The words the Merge LoRA page shows when a check or a merge ends."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.lora_merge_result import check_headline, start_headline


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("lora-merge",), status, exit_code=exit_code, error_lines=())


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "passed"),
        (job(JobStatus.FAILED, 1), "LoRA merge would not start"),
        (job(JobStatus.FAILED, 2), "could not run"),
        (job(JobStatus.FAILED, None), "could not run"),
        (job(JobStatus.CANCELLED, 130), "cancelled"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in check_headline(snapshot)


def test_the_start_headline_gives_the_file_or_what_to_do() -> None:
    done = start_headline(job(JobStatus.FINISHED), Path("/o/x.safetensors"))
    failed = start_headline(job(JobStatus.FAILED, 1), None)
    cancelled = start_headline(job(JobStatus.CANCELLED, 130), None)

    assert done == "The LoRA merge finished. File written: /o/x.safetensors"
    assert "failed" in failed and "Queue" in failed and ".partial" in failed
    assert "cancelled" in cancelled and "no LoRA was kept" in cancelled
    assert "Queue page" in start_headline(job(JobStatus.FINISHED), None)
