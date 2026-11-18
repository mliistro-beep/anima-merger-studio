"""The texts of the jobs that reach the window, in Italian: the same facts as in English, in
whole sentences, with the plural forms of the language."""

import pytest

from anima_merger.i18n import set_language
from anima_merger.jobs.coalesce import EventCoalescer
from anima_merger.jobs.drive import run_next
from anima_merger.jobs.events import LineEvent
from anima_merger.jobs.queue import JobQueue
from anima_merger.jobs.runner import JobOutcome, JobResult, run_command
from anima_merger.jobs.spec import JobSpec


@pytest.fixture(autouse=True)
def italian() -> None:
    set_language("it")


def flood(lines: int) -> str:
    coalescer = EventCoalescer(max_pending_lines=2)
    for number in range(lines):
        coalescer.add(1, LineEvent(stream="out", text=f"line {number}"))
    return coalescer.take().lines[0][1][0]


def test_the_note_of_dropped_lines_follows_the_italian_plural() -> None:
    assert (
        flood(3)
        == "[1 riga non è stata mostrata qui: il comando ne ha scritte troppe troppo in fretta]"
    )
    assert flood(5) == (
        "[3 righe non sono state mostrate qui: il comando ne ha scritte troppe troppo in fretta]"
    )


def test_a_command_that_cannot_start_is_told_in_italian() -> None:
    result = run_command(["/nonexistent/anima-merger-child"], on_event=lambda event: None)

    assert result.outcome is JobOutcome.FAILED
    assert result.error_lines[0].startswith(
        "Non è stato possibile avviare il comando (FileNotFoundError"
    )
    assert "Controlla che il Python" in result.error_lines[0]


def test_an_error_of_the_app_while_a_job_runs_is_told_in_italian() -> None:
    queue = JobQueue()
    queue.add(JobSpec("a", ("inspect", "a")))

    def broken(spec: JobSpec, **_rest: object) -> JobResult:
        raise RuntimeError("bug")

    with pytest.raises(RuntimeError):
        run_next(queue, run=broken)

    (job,) = queue.snapshots()
    assert job.error_lines[0].startswith(
        "Il lavoro si è fermato per un errore nell'app (RuntimeError)"
    )
