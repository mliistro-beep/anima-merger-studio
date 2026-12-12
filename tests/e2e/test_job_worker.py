"""The job worker: the end of each job is handled in the window's thread, once per job."""

import threading

from pytestqt.qtbot import QtBot

from anima_merger.jobs.queue import JobSnapshot
from anima_merger.jobs.spec import JobSpec
from anima_merger.ui.job_worker import JobWorker

from . import fakes


def test_every_outcome_comes_in_the_window_thread_once_per_job(qtbot: QtBot) -> None:
    worker = JobWorker(run=fakes.run_script(fakes.QUICK))
    seen: list[tuple[JobSnapshot, bool]] = []
    worker.outcome.connect(
        lambda job: seen.append((job, threading.current_thread() is threading.main_thread()))
    )

    for number in range(5):
        worker.submit(JobSpec(f"Job {number}", ("convert",)))
    qtbot.waitUntil(lambda: len(seen) == 5, timeout=60_000)

    assert all(in_main for _job, in_main in seen)
    assert sorted(job.job_id for job, _ in seen) == sorted({job.job_id for job, _ in seen})
    assert not worker.is_busy()
    worker.shutdown()


def test_a_job_whose_finished_signal_is_lost_still_ends(qtbot: QtBot) -> None:
    worker = JobWorker(run=fakes.run_script(fakes.QUICK))
    seen: list[JobSnapshot] = []
    worker.outcome.connect(seen.append)

    worker.submit(JobSpec("Lost signal", ("convert",)))
    thread = worker._thread
    assert thread is not None
    thread.finished.disconnect()  # as if Qt had dropped the delivery

    qtbot.waitUntil(lambda: len(seen) == 1, timeout=20_000)
    assert worker._thread is None and not worker.is_busy()
    worker.shutdown()


def test_a_job_removed_the_moment_it_ends_is_still_announced(qtbot: QtBot) -> None:
    """Remove finished clicked after the job ended in its thread and before the window heard of
    it: without its outcome the page that started it would stay busy for ever."""
    worker = JobWorker(run=fakes.run_script(fakes.QUICK))
    seen: list[JobSnapshot] = []
    worker.outcome.connect(seen.append)
    worker.submit(JobSpec("Just ended", ("convert",)))
    thread = worker._thread
    assert thread is not None and thread.wait(20_000)
    assert worker.queue.snapshots()[0].ended

    worker.remove_finished()
    qtbot.waitUntil(lambda: worker._thread is None, timeout=20_000)

    assert [job.label for job in seen] == ["Just ended"]
    worker.remove_finished()
    assert worker.queue.snapshots() == ()
    worker.shutdown()
