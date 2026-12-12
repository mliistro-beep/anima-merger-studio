"""The job queue: pure state, no threads."""

import dataclasses
import threading
import time

import pytest

from anima_merger.jobs.events import ExitEvent, LineEvent, ProgressEvent
from anima_merger.jobs.queue import JobQueue, JobQueueError, JobStatus
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec


def _spec(label: str) -> JobSpec:
    return JobSpec(label, ("inspect", label))


def _result(outcome: JobOutcome, code: int | None, errors: tuple[str, ...] = ()) -> JobResult:
    return JobResult(outcome, code, errors)


def _statuses(queue: JobQueue) -> list[JobStatus]:
    return [job.status for job in queue.snapshots()]


def test_a_new_queue_is_empty() -> None:
    assert JobQueue().snapshots() == ()


def test_add_gives_increasing_ids_and_waiting_snapshots() -> None:
    queue = JobQueue()

    first = queue.add(_spec("a"))
    second = queue.add(_spec("b"))

    assert (first.job_id, second.job_id) == (1, 2)
    assert first.status is JobStatus.WAITING
    assert (first.label, first.args) == ("a", ("inspect", "a"))
    assert (first.progress, first.exit_code, first.error_lines) == (None, None, ())
    assert first.cancel_requested is False
    assert [job.label for job in queue.snapshots()] == ["a", "b"]


def test_snapshots_are_frozen_values() -> None:
    queue = JobQueue()
    snapshot = queue.add(_spec("a"))

    queue.start_next()

    assert snapshot.status is JobStatus.WAITING  # the old snapshot did not change
    with pytest.raises(Exception, match="cannot assign"):
        snapshot.status = JobStatus.RUNNING  # type: ignore[misc]


def test_jobs_start_one_at_a_time_in_order() -> None:
    queue = JobQueue()
    queue.add(_spec("a"))
    queue.add(_spec("b"))

    first = queue.start_next()
    assert first is not None and first.label == "a" and first.status is JobStatus.RUNNING
    assert queue.start_next() is None  # one is still running
    assert _statuses(queue) == [JobStatus.RUNNING, JobStatus.WAITING]

    queue.finish(first.job_id, _result(JobOutcome.FINISHED, 0))
    second = queue.start_next()
    assert second is not None and second.label == "b"


def test_start_next_on_an_empty_queue_is_none() -> None:
    assert JobQueue().start_next() is None


def test_progress_events_update_the_last_progress_and_other_events_do_not() -> None:
    queue = JobQueue()
    job = queue.add(_spec("a"))
    queue.start_next()
    progress = ProgressEvent(phase="map", done=2, total=5)

    queue.apply_event(job.job_id, LineEvent(stream="out", text="hello"))
    assert queue.get(job.job_id).progress is None
    queue.apply_event(job.job_id, progress)
    queue.apply_event(job.job_id, ExitEvent(code=0))

    assert queue.get(job.job_id).progress == progress


@pytest.mark.parametrize(
    ("outcome", "code", "status"),
    [
        (JobOutcome.FINISHED, 0, JobStatus.FINISHED),
        (JobOutcome.FAILED, 1, JobStatus.FAILED),
        (JobOutcome.CANCELLED, 130, JobStatus.CANCELLED),
    ],
)
def test_finish_records_the_outcome_the_exit_code_and_the_error_lines(
    outcome: JobOutcome, code: int, status: JobStatus
) -> None:
    queue = JobQueue()
    job = queue.add(_spec("a"))
    queue.start_next()

    done = queue.finish(job.job_id, _result(outcome, code, ("bad",)))

    assert (done.status, done.exit_code, done.error_lines) == (status, code, ("bad",))
    assert queue.get(job.job_id) == done


def test_cancelling_a_waiting_job_ends_it_at_once_and_it_never_runs() -> None:
    queue = JobQueue()
    queue.add(_spec("a"))
    waiting = queue.add(_spec("b"))
    queue.start_next()

    cancelled = queue.cancel(waiting.job_id)

    assert cancelled.status is JobStatus.CANCELLED
    assert queue.is_cancel_requested(waiting.job_id)
    queue.finish(1, _result(JobOutcome.FINISHED, 0))
    assert queue.start_next() is None


def test_cancelling_a_running_job_only_asks_for_it() -> None:
    queue = JobQueue()
    job = queue.add(_spec("a"))
    queue.start_next()
    assert not queue.is_cancel_requested(job.job_id)

    asked = queue.cancel(job.job_id)

    assert asked.status is JobStatus.RUNNING and asked.cancel_requested
    assert queue.is_cancel_requested(job.job_id)
    done = queue.finish(job.job_id, _result(JobOutcome.CANCELLED, 130))
    assert done.status is JobStatus.CANCELLED


def test_cancelling_an_ended_job_changes_nothing() -> None:
    queue = JobQueue()
    job = queue.add(_spec("a"))
    queue.start_next()
    done = queue.finish(job.job_id, _result(JobOutcome.FINISHED, 0))

    assert queue.cancel(job.job_id) == done


def test_remove_finished_drops_only_ended_jobs_and_returns_them() -> None:
    queue = JobQueue()
    for label in "abcd":
        queue.add(_spec(label))
    queue.start_next()
    queue.finish(1, _result(JobOutcome.FINISHED, 0))
    queue.start_next()
    queue.finish(2, _result(JobOutcome.FAILED, 1))
    queue.start_next()  # job 3 runs, job 4 waits
    queue.cancel(4)

    removed = queue.remove_finished()

    assert [job.job_id for job in removed] == [1, 2, 4]
    assert [job.job_id for job in queue.snapshots()] == [3]
    assert queue.add(_spec("e")).job_id == 5  # ids are not reused


def test_an_unknown_job_is_a_typed_error() -> None:
    queue = JobQueue()

    for call in (
        lambda: queue.get(9),
        lambda: queue.cancel(9),
        lambda: queue.is_cancel_requested(9),
        lambda: queue.apply_event(9, ExitEvent(code=0)),
        lambda: queue.finish(9, _result(JobOutcome.FINISHED, 0)),
    ):
        with pytest.raises(JobQueueError, match="9"):
            call()


def test_finishing_a_job_that_is_not_running_is_a_typed_error() -> None:
    queue = JobQueue()
    job = queue.add(_spec("a"))

    with pytest.raises(JobQueueError, match="not running"):
        queue.finish(job.job_id, _result(JobOutcome.FINISHED, 0))


def test_a_cancel_and_a_progress_from_two_threads_are_both_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `replace` is made slow, so the two updates overlap unless the queue serialises them.
    from anima_merger.jobs import queue as queue_module

    real_replace = dataclasses.replace
    first_inside = threading.Event()

    def slow_replace(job, **changes):  # type: ignore[no-untyped-def]
        if "progress" in changes:
            first_inside.set()
            time.sleep(0.2)
        return real_replace(job, **changes)

    queue = JobQueue()
    queue.add(_spec("a"))
    queue.start_next()
    monkeypatch.setattr(queue_module, "replace", slow_replace)
    progress = ProgressEvent(phase="p", done=1, total=2)
    worker = threading.Thread(target=queue.apply_event, args=(1, progress))

    worker.start()
    assert first_inside.wait(10)
    queue.cancel(1)  # from the GUI thread, while the worker is in the middle of its update
    worker.join(10)

    final = queue.get(1)
    assert final.cancel_requested is True
    assert final.progress == progress
    assert queue.is_cancel_requested(1) is True


def test_many_updates_from_two_threads_lose_nothing() -> None:
    queue = JobQueue()
    for label in "abcd":
        queue.add(_spec(label))
    queue.start_next()
    stop = threading.Event()

    def worker() -> None:
        done = 0
        while not stop.is_set():
            done += 1
            queue.apply_event(1, ProgressEvent(phase="p", done=done, total=10**9))
            queue.snapshots()

    thread = threading.Thread(target=worker)
    thread.start()
    for job_id in (2, 3, 4, 1):
        queue.cancel(job_id)
    stop.set()
    thread.join(10)

    assert all(job.cancel_requested for job in queue.snapshots())


def test_remove_finished_can_be_limited_to_some_jobs() -> None:
    queue = JobQueue()
    for label in "ab":
        job = queue.add(_spec(label))
        queue.start_next()
        queue.finish(job.job_id, _result(JobOutcome.FINISHED, 0))

    removed = queue.remove_finished(only={1})

    assert [job.job_id for job in removed] == [1]
    assert [job.job_id for job in queue.snapshots()] == [2]
