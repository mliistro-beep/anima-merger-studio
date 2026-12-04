"""A LoRA of the Library handed to another page (no Qt).

The Library sends the epoch selected in its detail. Analysis gets it as its file (the page does
not start: the user presses Analyze). The Preview and Compatibility pages get it added to their
list of LoRAs, at the default strength, instead of a list replaced: a Library is where several
LoRAs are picked one after the other to be tried together. A file already in the list is not
added twice, an empty row is filled first, and a full list is said with what to do.
"""

import os
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from anima_merger.i18n import N_, t
from anima_merger.viewmodel.bake_form import BakeLoraRow


class SendTarget(StrEnum):
    """The page a LoRA of the Library is sent to (the keys of the pages)."""

    PREVIEW = "preview"
    ANALYSIS = "analysis"
    COMPAT = "compatibility"


_PAGE_NAMES = {
    SendTarget.PREVIEW: N_("Preview"),
    SendTarget.ANALYSIS: N_("Analysis"),
    SendTarget.COMPAT: N_("Compatibility"),
}


def page_name(target: SendTarget) -> str:
    return t(_PAGE_NAMES[target])


def _same(row: BakeLoraRow, path: Path) -> bool:
    text = row.path.strip()
    return bool(text) and os.path.abspath(text) == os.path.abspath(path)


def rows_with(
    rows: Sequence[BakeLoraRow], path: Path, maximum: int
) -> tuple[BakeLoraRow, ...] | None:
    """`rows` with the LoRA at `path` added: in the first row without a file, else at the end.
    The same rows when it is there already; None when the list is full."""
    if any(_same(row, path) for row in rows):
        return tuple(rows)
    added = BakeLoraRow(str(path))
    empty = next((index for index, row in enumerate(rows) if not row.path.strip()), None)
    if empty is not None:
        return (*rows[:empty], added, *rows[empty + 1 :])
    if len(rows) >= maximum:
        return None
    return (*rows, added)


def full_text(target: SendTarget, maximum: int) -> str:
    return t(
        "The list of the {page} page is full ({maximum} LoRAs). Take a LoRA out of it, then "
        "send this one again.",
        page=page_name(target),
        maximum=maximum,
    )
