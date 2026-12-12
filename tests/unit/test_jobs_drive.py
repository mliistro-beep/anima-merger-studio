"""Running the queue one job after the other, the way the app's worker will."""

from pathlib import Path

from anima_merger.jobs.drive import run_next
from anima_merger.jobs.events import ExitEvent, JobEvent, ProgressEvent
from anima_merger.jobs.queue import JobQueue, JobStatus
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec


def test_run_next_runs_the_first_waiting_job_and_records_progress_and_the_result() -> None:
    queue = JobQueue()
    queue.add(JobSpec("a", ("inspect", "a")))
    queue.add(JobSpec("b", ("inspect", "b")))
    forwarded: list[tuple[int, JobEvent]] = []
    progress = ProgressEvent(phase="p", done=1, total=2)

    def fake_run(spec: JobSpec, *, on_event, cancel, **_rest: object) -> JobResult:  # type: ignore[no-untyped-def]
        assert spec.label == "a"
        assert cancel() is False
        on_event(progress)
        assert queue.get(1).progress == progress  # the queue saw it while the job ran
        on_event(ExitEvent(code=0))
        return JobResult(JobOutcome.FINISHED, 0, ())

    done = run_next(queue, run=fake_run, on_event=lambda job_id, e: forwarded.append((job_id, e)))

    assert done is not None and done.status is JobStatus.FINISHED
    assert done.progress == progress
    assert forwarded == [(1, progress), (1, ExitEvent(code=0))]
    assert [j.status for j in queue.snapshots()] == [JobStatus.FINISHED, JobStatus.WAITING]


def test_run_next_passes_a_cancel_that_follows_the_queue() -> None:
    queue = JobQueue()
    job = queue.add(JobSpec("a", ("inspect", "a")))

    def fake_run(spec: JobSpec, *, on_event, cancel, **_rest: object) -> JobResult:  # type: ignore[no-untyped-def]
        assert cancel() is False
        queue.cancel(job.job_id)
        assert cancel() is True
        on_event(ExitEvent(code=130))
        return JobResult(JobOutcome.CANCELLED, 130, ())

    done = run_next(queue, run=fake_run)

    assert done is not None and done.status is JobStatus.CANCELLED


def test_run_next_does_nothing_when_nothing_waits() -> None:
    assert run_next(JobQueue()) is None


def test_a_run_that_raises_ends_the_job_as_failed_and_propagates() -> None:
    import pytest

    queue = JobQueue()
    queue.add(JobSpec("a", ("inspect", "a")))

    def broken(spec: JobSpec, **_rest: object) -> JobResult:
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError, match="bug"):
        run_next(queue, run=broken)

    done = queue.get(1)
    assert done.status is JobStatus.FAILED
    assert "RuntimeError" in done.error_lines[0]
    assert "try it again" in done.error_lines[0].lower()


def test_a_job_runs_in_the_folder_it_was_queued_with() -> None:
    queue = JobQueue()
    queue.add(JobSpec("in /m", ("inspect", "a"), cwd=Path("/m")))
    queue.add(JobSpec("here", ("inspect", "b")))
    folders: list[Path | None] = []

    def fake_run(spec: JobSpec, *, on_event, cancel, **_rest: object) -> JobResult:  # type: ignore[no-untyped-def]
        folders.append(spec.cwd)
        return JobResult(JobOutcome.FINISHED, 0, ())

    run_next(queue, run=fake_run)
    run_next(queue, run=fake_run)

    assert folders == [Path("/m"), None]
    assert queue.snapshots()[0].cwd == Path("/m")
