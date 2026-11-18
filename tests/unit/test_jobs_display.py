"""The words and numbers the queue page shows for a job."""

import pytest

from anima_merger.jobs.display import (
    detail_text,
    human_size,
    progress_permille,
    progress_text,
    status_text,
)
from anima_merger.jobs.events import ProgressEvent
from anima_merger.jobs.queue import JobSnapshot, JobStatus


def progress(done: int, total: int, unit: str = "items", phase: str | None = None) -> ProgressEvent:
    return ProgressEvent(phase=phase, done=done, total=total, unit=unit)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "0 B"),
        (999, "999 B"),
        (1000, "1.0 KB"),
        (1500, "1.5 KB"),
        (1_500_000, "1.5 MB"),
        (4_200_000_000, "4.2 GB"),
        (1_234_000_000_000, "1.2 TB"),
        (5_000_000_000_000_000, "5000.0 TB"),
    ],
)
def test_sizes_are_shown_in_powers_of_1000(size: int, text: str) -> None:
    assert human_size(size) == text


def test_a_negative_size_is_refused() -> None:
    with pytest.raises(ValueError, match="negative"):
        human_size(-1)


@pytest.mark.parametrize(
    ("event", "permille"),
    [
        (None, 0),
        (progress(0, 0), 0),
        (progress(0, 10), 0),
        (progress(5, 10), 500),
        (progress(1, 3), 333),
        (progress(10, 10), 1000),
        (progress(11, 10), 1000),
        (progress(2**40, 2**41, "bytes"), 500),
    ],
)
def test_the_bar_value_is_in_permille_so_big_byte_counts_fit(
    event: ProgressEvent | None, permille: int
) -> None:
    assert progress_permille(event) == permille


@pytest.mark.parametrize(
    ("event", "text"),
    [
        (None, ""),
        (progress(12, 50), "12 / 50"),
        (progress(12, 0), "12"),
        (progress(1_200_000_000, 4_200_000_000, "bytes"), "1.2 GB / 4.2 GB"),
        (progress(1_200_000, 0, "bytes"), "1.2 MB"),
        (progress(3, 4, phase="Writing"), "Writing: 3 / 4"),
    ],
)
def test_progress_is_shown_in_words_a_person_reads(event: ProgressEvent | None, text: str) -> None:
    assert progress_text(event) == text


def job(status: JobStatus, **changes: object) -> JobSnapshot:
    return JobSnapshot(1, "Merge", ("merge",), status, **changes)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("snapshot", "text"),
    [
        (job(JobStatus.WAITING), "Waiting"),
        (job(JobStatus.RUNNING), "Running"),
        (job(JobStatus.RUNNING, cancel_requested=True), "Cancelling"),
        (job(JobStatus.FINISHED), "Finished"),
        (job(JobStatus.FAILED), "Failed"),
        (job(JobStatus.CANCELLED), "Cancelled"),
    ],
)
def test_every_status_has_a_plain_word(snapshot: JobSnapshot, text: str) -> None:
    assert status_text(snapshot) == text


def test_a_failed_job_says_what_to_do_with_the_exit_code() -> None:
    text = detail_text(job(JobStatus.FAILED, exit_code=1))

    assert "exit code 1" in text
    assert "log" in text


def test_a_job_that_could_not_run_says_so() -> None:
    text = detail_text(job(JobStatus.FAILED, exit_code=None, error_lines=("boom",)))

    assert "could not run" in text
    assert "boom" in text


@pytest.mark.parametrize(
    ("status", "word"),
    [
        (JobStatus.WAITING, "waiting"),
        (JobStatus.FINISHED, "finished"),
        (JobStatus.CANCELLED, "cancelled"),
    ],
)
def test_the_other_statuses_have_a_short_explanation(status: JobStatus, word: str) -> None:
    assert word in detail_text(job(status)).lower()


def test_a_running_job_needs_no_explanation() -> None:
    assert detail_text(job(JobStatus.RUNNING)) == ""
    assert "stop" in detail_text(job(JobStatus.RUNNING, cancel_requested=True)).lower()


def test_a_known_phase_is_shown_in_the_language_of_the_app() -> None:
    from anima_merger.i18n import set_language
    from anima_merger.jobs.display import progress_text

    progress = ProgressEvent(phase="merge", done=1, total=2)

    assert progress_text(progress) == "merge: 1 / 2"
    set_language("it")
    assert progress_text(progress) == "merge: 1 / 2"
    assert progress_text(ProgressEvent(phase="remap", done=1, total=2)) == "rimappatura: 1 / 2"
    assert (
        progress_text(ProgressEvent(phase="Checking model-x", done=1, total=2))
        == "Controllo di model-x: 1 / 2"
    )
    assert (
        progress_text(ProgressEvent(phase="Downloading model-x", done=1, total=2))
        == "Download di model-x: 1 / 2"
    )


def test_an_unknown_phase_stays_as_it_arrives() -> None:
    from anima_merger.i18n import set_language
    from anima_merger.jobs.display import progress_text

    set_language("it")

    assert progress_text(ProgressEvent(phase="Some new phase", done=1, total=2)) == (
        "Some new phase: 1 / 2"
    )


def test_a_failed_job_with_no_error_lines_says_only_that_it_did_not_finish() -> None:
    text = detail_text(job(JobStatus.FAILED, exit_code=None, error_lines=()))

    assert text == "The job could not run to its end."
