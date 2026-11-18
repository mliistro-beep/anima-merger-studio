"""The words the Bake page shows when a check or a bake ends (no Qt).

Finding the written file and the text of a check are the same as for a merge
(`merge_result.written_file`, `check_text`); the sentences say "bake", and the text encoder files
that `--te-dir` saved are read from the lines of the command.
"""

import re
from collections.abc import Iterable
from pathlib import Path

from anima_merger.i18n import t, tn
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.merge_result import check_text, written_file

_TE_SAVED = re.compile(r"Text encoder part saved: (?P<path>.+)")
_CHECK_ERRORS_EXIT = 1  # the exit code of a check that found errors

__all__ = [
    "check_headline",
    "check_text",
    "start_headline",
    "text_encoder_text",
    "written_file",
]


def text_encoder_text(lines: Iterable[str]) -> str:
    """A sentence on the text encoder files the command says it saved (`Text encoder part saved:
    PATH`), or "". A path is named only when a file is there: the line carries the name made
    printable (`safe_text`), which may differ from the real one, so other files are only counted."""
    found: list[Path] = []
    unknown = 0
    for line in lines:
        match = _TE_SAVED.fullmatch(line)
        if match is None:
            continue
        path = Path(match.group("path"))
        if path.is_file():
            found.append(path)
        else:
            unknown += 1
    parts = []
    if found:
        parts.append(
            t(
                "Text encoder files written: {paths}",
                paths=", ".join(str(path) for path in found),
            )
        )
    if unknown:
        parts.append(
            tn(
                "{count} text encoder file was written: see the log in the Queue page for the name",
                "{count} text encoder files were written: see the log in the Queue page for the "
                "names",
                unknown,
            )
        )
    return ". ".join(parts)


def check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of a check."""
    if job.status is JobStatus.FINISHED:
        return t("The check passed. Nothing was written.")
    if job.status is JobStatus.CANCELLED:
        return t("The check was cancelled. Nothing was written.")
    if job.exit_code == _CHECK_ERRORS_EXIT:
        return t(
            "The check found errors, so the bake would not start. Read them below and fix "
            "what they say. Nothing was written."
        )
    return t("The check could not run to its end. Read the lines below. Nothing was written.")


def start_headline(job: JobSnapshot, written: Path | None, te_text: str = "") -> str:
    """One or two sentences on how a bake ended."""
    if job.status is JobStatus.FINISHED:
        if written is None:
            return t("The bake finished. Look at the log in the Queue page for the file.")
        if te_text:
            return t(
                "The bake finished. File written: {path}. {text_encoder}",
                path=written,
                text_encoder=te_text,
            )
        return t("The bake finished. File written: {path}", path=written)
    if job.status is JobStatus.CANCELLED:
        return t("The bake was cancelled; no checkpoint was kept.")
    return t(
        "The bake failed, and no finished file was kept (a file ending in .partial is "
        "unfinished and can be deleted). Open the Queue page, read the last lines of the log, "
        "fix what they say and start again."
    )
