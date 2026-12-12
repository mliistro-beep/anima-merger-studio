"""Which job the queue page selects when the list changes."""

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.selection import job_to_select


def jobs(*specs: tuple[int, JobStatus]) -> tuple[JobSnapshot, ...]:
    return tuple(
        JobSnapshot(job_id, f"job {job_id}", ("inspect",), status) for job_id, status in specs
    )


def test_a_new_job_is_selected_when_nothing_is() -> None:
    now = jobs((1, JobStatus.WAITING))

    assert job_to_select(None, frozenset(), now) == 1


def test_the_newest_of_several_new_jobs_is_selected() -> None:
    now = jobs((1, JobStatus.WAITING), (2, JobStatus.WAITING))

    assert job_to_select(None, frozenset(), now) == 2


def test_a_job_the_user_selected_that_is_waiting_or_running_is_kept() -> None:
    for status in (JobStatus.WAITING, JobStatus.RUNNING):
        now = jobs((1, status), (2, JobStatus.WAITING))
        assert job_to_select(1, frozenset({1}), now) == 1


def test_a_new_job_replaces_a_selected_job_that_has_ended() -> None:
    for status in (JobStatus.FINISHED, JobStatus.FAILED, JobStatus.CANCELLED):
        now = jobs((1, status), (2, JobStatus.WAITING))
        assert job_to_select(1, frozenset({1}), now) == 2


def test_without_a_new_job_the_selection_stays_even_if_it_ended() -> None:
    now = jobs((1, JobStatus.FINISHED))

    assert job_to_select(1, frozenset({1}), now) == 1
    assert job_to_select(None, frozenset({1}), now) is None


def test_a_selection_that_was_removed_gives_way_to_a_new_job() -> None:
    now = jobs((2, JobStatus.WAITING))

    assert job_to_select(1, frozenset({1}), now) == 2


def test_nothing_is_selected_when_the_list_is_empty() -> None:
    assert job_to_select(None, frozenset(), ()) is None


def test_a_selected_job_that_was_removed_gives_none_when_nothing_is_new() -> None:
    now = jobs((2, JobStatus.WAITING))

    assert job_to_select(1, frozenset({1, 2}), now) is None


def test_nothing_selected_and_nothing_new_stays_none() -> None:
    assert job_to_select(None, frozenset({1}), jobs((1, JobStatus.WAITING))) is None
    assert job_to_select(None, frozenset(), ()) is None
