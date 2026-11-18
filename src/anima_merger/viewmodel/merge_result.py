"""The words the Merge page shows when a check or a merge ends (no Qt)."""

import re
from collections.abc import Iterable, Sequence
from pathlib import Path

from anima_merger.i18n import N_, t
from anima_merger.jobs.display import detail_text
from anima_merger.jobs.queue import JobSnapshot, JobStatus

_WRITTEN = re.compile(r"Written: (?P<path>.+) \([^()]*\)")
_CHECK_ERRORS_EXIT = 1  # the exit code of a check that found errors


def written_path(lines: Iterable[str]) -> Path | None:
    """The file the `Written: PATH (SIZE)` line of the command names (the last such line)."""
    found: Path | None = None
    for line in lines:
        match = _WRITTEN.fullmatch(line)
        if match is not None:
            found = Path(match.group("path"))
    return found


def written_file(target: Path | None, lines: Iterable[str], job: JobSnapshot) -> Path | None:
    """The file a merge made, or None when there is none to show.

    `target` is the `--out` path submitted with the job: the file is that one, confirmed on disk
    now, whatever the output of the command says. Only when no target is known is the
    `Written:` line used, and only for a file that exists. A job that did not finish has no
    result, even if it left a file behind."""
    if job.status is not JobStatus.FINISHED:
        return None
    if target is not None:
        return target if target.is_file() else None
    parsed = written_path(lines)
    return parsed if parsed is not None and parsed.is_file() else None


def check_text(lines: Sequence[str], job: JobSnapshot) -> str:
    """What the check printed, and when it did not end well why and what to do."""
    text = "\n".join(lines)
    if job.status is JobStatus.FINISHED:
        return text
    detail = detail_text(job)
    return f"{text}\n\n{detail}".strip()


_MERGE_ERRORS = N_(
    "The check found errors, so the merge would not start. Read them below and fix "
    "what they say. Nothing was written."
)


def check_headline(job: JobSnapshot, errors_found: str | None = None) -> str:
    """One sentence on the result of a check. `errors_found` is the whole sentence for a check
    that found errors, in the language of the app (the default speaks of the merge)."""
    if job.status is JobStatus.FINISHED:
        return t("The check passed. Nothing was written.")
    if job.status is JobStatus.CANCELLED:
        return t("The check was cancelled. Nothing was written.")
    if job.exit_code == _CHECK_ERRORS_EXIT:
        return errors_found if errors_found is not None else t(_MERGE_ERRORS)
    return t("The check could not run to its end. Read the lines below. Nothing was written.")


def start_headline(job: JobSnapshot, written: Path | None) -> str:
    """One or two sentences on how a merge ended."""
    if job.status is JobStatus.FINISHED:
        if written is None:
            return t("The merge finished. Look at the log in the Queue page for the file.")
        return t("The merge finished. File written: {path}", path=written)
    if job.status is JobStatus.CANCELLED:
        return t("The merge was cancelled; no file was kept.")
    return t(
        "The merge failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Open the Queue page, read the last lines of the log, "
        "fix what they say and start again."
    )
