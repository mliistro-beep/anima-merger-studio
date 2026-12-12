"""The words the Extract LoRA page shows when a check or an extraction ends (no Qt).

Finding the written file and the text of a check are the same as for the resize: the command
writes the table after the LoRA as `lora-resize` does (`cli_op_report.write_table`), and a start
whose table could not be written ends with exit code 1 while the LoRA stays, so
`lora_resize_result.written_file` and `table_asked` are used as they are. The sentences say "LoRA
extraction". A check reads the headers only: its headline says that no weight was read, so that
the energy kept is not expected there.
"""

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Final

from anima_merger.i18n import current_language, t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.lora_resize_result import table_asked, written_file
from anima_merger.viewmodel.merge_result import check_headline as shared_check_headline
from anima_merger.viewmodel.merge_result import check_text

__all__ = ["check_headline", "check_text", "energy_kept", "start_headline", "written_file"]

_ENERGY_LINE: Final = re.compile(r"Energy kept: (\d{1,3}(?:\.\d+)?%) overall\b", re.ASCII)


# The languages that write a decimal comma: the share the command prints ("98.6%") is shown so.
_DECIMAL_COMMA: Final = frozenset({"it"})


def _local_number(text: str) -> str:
    return text.replace(".", ",") if current_language() in _DECIMAL_COMMA else text


def energy_kept(lines: Sequence[str]) -> str | None:
    """The share of the difference the LoRA holds, as the command printed it ("17.4%"), or None
    when the log has no such line."""
    for line in lines:
        found = _ENERGY_LINE.match(line)
        if found is not None:
            return found.group(1)
    return None


def check_headline(job: JobSnapshot) -> str:
    """One sentence on the result of a check: the shared sentences of `merge_result`, with the
    passed one and the one for errors worded for the LoRA extraction."""
    if job.status is JobStatus.FINISHED:
        return t(
            "The check passed. Only the headers were read, so the energy kept is known only "
            "after Start. No LoRA was written."
        )
    return shared_check_headline(
        job,
        t(
            "The check found errors, so the LoRA extraction would not start. Read them below "
            "and fix what they say. Nothing was written."
        ),
    )


def start_headline(
    job: JobSnapshot, written: Path | None, args: Sequence[str], lines: Sequence[str] = ()
) -> str:
    """One sentence on how a LoRA extraction ended; `lines` is the log, where the command
    printed the energy kept."""
    if job.status is JobStatus.FINISHED:
        if written is None:
            return t(
                "The LoRA extraction finished. Look at the log in the Queue page for the file."
            )
        energy = energy_kept(lines)
        if energy is None:
            return t("The LoRA extraction finished. File written: {path}", path=written)
        return t(
            "The LoRA extraction finished. File written: {path}. Energy kept: {energy} of the "
            "difference between the two checkpoints (100% means nothing was lost).",
            path=written,
            energy=_local_number(energy),
        )
    if job.status is JobStatus.CANCELLED:
        return t("The LoRA extraction was cancelled; no LoRA was kept.")
    if written is not None and table_asked(args):
        return t(
            "The LoRA was written at {path} and is complete and usable, but the table could not "
            "be written. Open the Queue page and read the last lines of the log to see why.",
            path=written,
        )
    return t(
        "The LoRA extraction failed, and no finished file was kept (a file ending in .partial "
        "is unfinished and can be deleted). Open the Queue page, read the last lines of the "
        "log, fix what they say and start again."
    )
