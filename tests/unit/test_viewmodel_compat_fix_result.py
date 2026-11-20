"""The words the Fix conflict page shows when a check or a fix ends."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.compat_fix_result import (
    check_headline,
    json_asked,
    start_headline,
    written_file,
)

PLAIN = ("compat-fix", "--keep=/i/a", "--fix=/i/b", "--out=/o/x.safetensors", "--amount=1.0")
WITH_JSON = (*PLAIN, "--json=/o/r.json")


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("compat-fix",), status, exit_code=exit_code, error_lines=())


def test_the_json_is_asked_for_only_with_its_option() -> None:
    assert not json_asked(PLAIN) and json_asked(WITH_JSON)
    assert not json_asked(("compat-fix", "--", "--json=x.json"))  # nothing after --


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "passed. No LoRA was written"),
        (job(JobStatus.FAILED, 1), "conflict fix would not start"),
        (job(JobStatus.FAILED, 2), "could not run"),
        (job(JobStatus.CANCELLED, 130), "cancelled"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in check_headline(snapshot)


def test_the_start_headline_gives_the_file_and_what_to_do_next() -> None:
    done = start_headline(job(JobStatus.FINISHED), Path("/o/x.safetensors"), PLAIN)
    unknown = start_headline(job(JobStatus.FINISHED), None, PLAIN)
    failed = start_headline(job(JobStatus.FAILED, 1), None, PLAIN)
    cancelled = start_headline(job(JobStatus.CANCELLED, 130), None, PLAIN)

    assert "File written: /o/x.safetensors" in done and "Check the pair again" in done
    assert "Queue page" in unknown
    assert "failed" in failed and ".partial" in failed
    assert "cancelled" in cancelled


def test_a_lora_written_without_its_json_is_said_usable(tmp_path: Path) -> None:
    target = tmp_path / "x.safetensors"
    target.write_bytes(b"x")
    lines = [f"Written: {target} (1 B)", "Error: the JSON was not written"]
    snapshot = job(JobStatus.FAILED, 1)

    written = written_file(target, lines, snapshot)
    headline = start_headline(snapshot, written, WITH_JSON)

    assert written == target
    assert "complete and usable" in headline and "JSON report could not be written" in headline


def test_a_failure_without_a_json_is_a_failure(tmp_path: Path) -> None:
    target = tmp_path / "x.safetensors"

    assert written_file(target, [], job(JobStatus.FAILED, 1)) is None
    assert "failed" in start_headline(job(JobStatus.FAILED, 1), target, PLAIN)
