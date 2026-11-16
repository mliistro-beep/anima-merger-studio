"""Which job the queue page selects when its list changes (no Qt)."""

from collections.abc import Collection

from anima_merger.jobs.queue import JobSnapshot


def job_to_select(
    selected_id: int | None, known_ids: Collection[int], snapshots: tuple[JobSnapshot, ...]
) -> int | None:
    """The id to select after the list changed to `snapshots`.

    A job that was not in the list before (`known_ids`) is selected, so that its log shows and
    it can be cancelled, unless the user has selected a job that is still waiting or running:
    that choice is never taken away. A selected job that ended, or was removed, gives way to a
    new one. Without a new job the selection stays, except that a job no longer in the list
    gives None.
    """
    new = [job.job_id for job in snapshots if job.job_id not in known_ids]
    if not new:
        listed = any(job.job_id == selected_id for job in snapshots)
        return selected_id if listed else None
    current = next((job for job in snapshots if job.job_id == selected_id), None)
    if current is not None and not current.ended:
        return selected_id
    return new[-1]
