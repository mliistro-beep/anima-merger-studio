"""The words the Merge page shows when a check or a merge ends."""

from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.merge_result import (
    check_headline,
    check_text,
    start_headline,
    written_file,
    written_path,
)


def job(status: JobStatus, exit_code: int | None = 0, errors: tuple[str, ...] = ()) -> JobSnapshot:
    return JobSnapshot(1, "x", ("merge",), status, exit_code=exit_code, error_lines=errors)


def test_the_written_path_is_read_from_the_line_of_the_command() -> None:
    lines = ["Merge: weighted_sum", "Written: /out/my model.safetensors (56.0 MB)", "Tensors: 3"]

    assert written_path(lines) == Path("/out/my model.safetensors")


def test_a_name_with_brackets_and_an_unknown_size_are_read() -> None:
    assert written_path(["Written: /o/x (1).safetensors (-)"]) == Path("/o/x (1).safetensors")


def test_the_last_written_line_counts_and_none_gives_none() -> None:
    assert written_path(["Written: /a.safetensors (1 B)", "Written: /b.safetensors (1 B)"]) == (
        Path("/b.safetensors")
    )
    assert written_path(["nothing here", "Written:/x"]) is None
    assert written_path([]) is None


def test_the_check_text_is_the_lines_of_the_command() -> None:
    text = check_text(["one", "two"], job(JobStatus.FINISHED))

    assert text == "one\ntwo"


def test_a_check_that_could_not_run_adds_why() -> None:
    text = check_text([], job(JobStatus.FAILED, None, ("no python",)))

    assert "could not run" in text and "no python" in text


def test_a_failed_check_with_lines_keeps_them_and_adds_what_to_do() -> None:
    text = check_text(["Check failed: 1 error"], job(JobStatus.FAILED, 1))

    assert text.startswith("Check failed: 1 error") and "failed (exit code 1)" in text


def test_a_cancelled_check_says_nothing_was_written() -> None:
    assert "cancelled" in check_text([], job(JobStatus.CANCELLED, 130)).lower()


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "passed"),
        (job(JobStatus.FAILED, 1), "found errors"),
        (job(JobStatus.FAILED, 2), "could not run"),
        (job(JobStatus.FAILED, None), "could not run"),
        (job(JobStatus.CANCELLED, 130), "cancelled"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in check_headline(snapshot)


def test_the_merge_headline_gives_the_file_or_what_to_do() -> None:
    done = start_headline(job(JobStatus.FINISHED), Path("/o/x.safetensors"))
    failed = start_headline(job(JobStatus.FAILED, 1), None)
    cancelled = start_headline(job(JobStatus.CANCELLED, 130), None)

    assert "/o/x.safetensors" in done
    assert "failed" in failed and "Queue" in failed
    assert "cancelled" in cancelled and "no file" in cancelled
    assert "finished" in start_headline(job(JobStatus.FINISHED), None)


def test_the_written_file_is_the_one_submitted_when_it_exists(tmp_path: Path) -> None:
    target = tmp_path / "out.safetensors"
    target.write_bytes(b"x")

    found = written_file(
        target, [f"Written: {tmp_path / 'other.safetensors'} (1 B)"], job(JobStatus.FINISHED)
    )

    assert found == target  # the line of the command does not decide where the file is


def test_a_finished_job_whose_file_is_not_there_has_no_written_file(tmp_path: Path) -> None:
    target = tmp_path / "out.safetensors"

    assert written_file(target, [f"Written: {target} (1 B)"], job(JobStatus.FINISHED)) is None


def test_a_folder_is_not_a_written_file(tmp_path: Path) -> None:
    target = tmp_path / "out.safetensors"
    target.mkdir()

    assert written_file(target, [], job(JobStatus.FINISHED)) is None


@pytest.mark.parametrize("status", [JobStatus.FAILED, JobStatus.CANCELLED])
def test_a_job_that_did_not_finish_has_no_written_file(tmp_path: Path, status: JobStatus) -> None:
    target = tmp_path / "out.safetensors"
    target.write_bytes(b"x")  # a leftover is not a result

    assert written_file(target, [], job(status, 1)) is None


def test_the_line_of_the_command_is_only_a_fallback_without_a_submitted_path(
    tmp_path: Path,
) -> None:
    made = tmp_path / "made.safetensors"
    made.write_bytes(b"x")
    line = [f"Written: {made} (1 B)"]

    assert written_file(None, line, job(JobStatus.FINISHED)) == made
    assert (
        written_file(None, [f"Written: {tmp_path / 'gone'} (1 B)"], job(JobStatus.FINISHED)) is None
    )
    assert written_file(None, [], job(JobStatus.FINISHED)) is None
