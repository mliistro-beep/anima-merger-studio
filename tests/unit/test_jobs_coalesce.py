"""Coalescing of the events of a child before they reach the window."""

import threading

from anima_merger.jobs.coalesce import EventCoalescer
from anima_merger.jobs.events import ExitEvent, LineEvent, ProgressEvent, RawLineEvent


def line(text: str) -> LineEvent:
    return LineEvent(stream="out", text=text)


def progress(done: int) -> ProgressEvent:
    return ProgressEvent(phase=None, done=done, total=100)


def test_a_new_coalescer_has_nothing_to_show() -> None:
    batch = EventCoalescer().take()

    assert batch.lines == ()
    assert batch.empty


def test_lines_come_out_in_order_and_only_once() -> None:
    coalescer = EventCoalescer()
    for text in ("a", "b", "c"):
        coalescer.add(1, line(text))

    assert coalescer.take().lines == ((1, ("a", "b", "c")),)
    assert coalescer.take().empty


def test_lines_of_two_jobs_are_grouped_by_job_in_first_seen_order() -> None:
    coalescer = EventCoalescer()
    coalescer.add(2, line("x"))
    coalescer.add(1, line("a"))
    coalescer.add(2, line("y"))

    assert coalescer.take().lines == ((2, ("x", "y")), (1, ("a",)))


def test_raw_lines_of_stderr_are_lines_too() -> None:
    coalescer = EventCoalescer()
    coalescer.add(1, RawLineEvent(stream="err", text="Traceback"))

    assert coalescer.take().lines == ((1, ("Traceback",)),)


def test_progress_events_add_nothing_because_the_queue_keeps_the_last_value() -> None:
    coalescer = EventCoalescer()
    for done in range(1000):
        coalescer.add(7, progress(done))

    batch = coalescer.take()

    assert batch.lines == ()
    assert batch.empty
    assert not hasattr(batch, "progress")


def test_the_exit_event_shows_nothing() -> None:
    coalescer = EventCoalescer()
    coalescer.add(1, ExitEvent(code=0))

    assert coalescer.take().empty


def test_a_flood_keeps_the_newest_lines_and_says_how_many_were_dropped() -> None:
    coalescer = EventCoalescer(max_pending_lines=100)
    for number in range(100_000):
        coalescer.add(1, line(f"line {number}"))

    ((job_id, lines),) = coalescer.take().lines

    assert job_id == 1
    assert len(lines) == 101
    assert "99900" in lines[0] and "not shown" in lines[0]
    assert lines[1] == "line 99900"
    assert lines[-1] == "line 99999"


def test_the_drop_count_starts_again_after_a_take() -> None:
    coalescer = EventCoalescer(max_pending_lines=2)
    for number in range(5):
        coalescer.add(1, line(str(number)))
    coalescer.take()
    coalescer.add(1, line("later"))

    assert coalescer.take().lines == ((1, ("later",)),)


def test_the_limit_is_per_job() -> None:
    coalescer = EventCoalescer(max_pending_lines=2)
    for number in range(4):
        coalescer.add(1, line(f"a{number}"))
    coalescer.add(2, line("b"))

    batch = dict(coalescer.take().lines)

    assert batch[2] == ("b",)
    assert batch[1][-2:] == ("a2", "a3")


def test_it_is_safe_to_add_from_several_threads() -> None:
    coalescer = EventCoalescer(max_pending_lines=100_000)

    def work(job_id: int) -> None:
        for number in range(1000):
            coalescer.add(job_id, line(str(number)))
            coalescer.add(job_id, progress(number))

    threads = [threading.Thread(target=work, args=(job_id,)) for job_id in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    batch = coalescer.take()

    assert sorted(job_id for job_id, _ in batch.lines) == [0, 1, 2, 3]
    assert all(len(lines) == 1000 for _, lines in batch.lines)


def test_the_limit_must_be_positive() -> None:
    import pytest

    with pytest.raises(ValueError, match="at least 1"):
        EventCoalescer(max_pending_lines=0)
