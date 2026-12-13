"""A LoRA of the Library handed to another page (no Qt).

The Library sends the epoch selected in its detail. Analysis gets it as its file (the page does
not start: the user presses Analyze). The Preview and Compatibility pages get it added to their
list of LoRAs, at the default strength, instead of a list replaced: a Library is where several
LoRAs are picked one after the other to be tried together. A file already in the list is not
added twice, an empty row is filled first, and a full list is said with what to do. Convert and
remap gets it as its file, with the remap chosen; a file it already has is replaced only after a
question (`replace_question`).
"""

import os
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from anima_merger.i18n import N_, t
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.path_text import expand_home


class SendTarget(StrEnum):
    """The page a LoRA of the Library is sent to (the keys of the pages)."""

    PREVIEW = "preview"
    ANALYSIS = "analysis"
    COMPAT = "compatibility"
    REMAP = "convert"


_PAGE_NAMES = {
    SendTarget.PREVIEW: N_("Preview"),
    SendTarget.ANALYSIS: N_("Analysis"),
    SendTarget.COMPAT: N_("Compatibility"),
    SendTarget.REMAP: N_("Convert and remap"),
}


def page_name(target: SendTarget) -> str:
    return t(_PAGE_NAMES[target])


def same_file(text: str, path: Path) -> bool:
    """Whether the path written in a field is `path` (an empty field is not)."""
    written = expand_home(text).strip()
    return bool(written) and os.path.abspath(written) == os.path.abspath(path)


def replace_question(file: str, out: str, path: Path) -> str:
    """What to ask before the Convert page, with `file` and the output `out` written in it, gets
    `path` as its file; "" when there is nothing to lose."""
    if not file.strip() or same_file(file, path):
        return ""
    old = Path(file.strip())
    # The epochs of two trainings may have the same name: their folders tell them apart.
    same_name = old.name == path.name
    names = {
        "old": str(old) if same_name else old.name,
        "new": str(path) if same_name else path.name,
    }
    if out.strip():
        return t(
            "The Convert and remap page already has the file {old}. Replace it with {new}? The "
            "Output file written there is emptied too, because it was for the other file.",
            **names,
        )
    return t(
        "The Convert and remap page already has the file {old}. Replace it with {new}?", **names
    )


def rows_with(
    rows: Sequence[BakeLoraRow], path: Path, maximum: int
) -> tuple[BakeLoraRow, ...] | None:
    """`rows` with the LoRA at `path` added: in the first row without a file, else at the end.
    The same rows when it is there already; None when the list is full."""
    if any(same_file(row.path, path) for row in rows):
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
