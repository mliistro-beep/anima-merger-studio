"""The table of the Library page: one row per training, filtered like `anima-merger library list`.

The texts of a row come from the file shown (the chosen epoch, else the last). The trigger words
are those of the user, else those proposed from the file, marked as proposed.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from anima_merger.i18n import N_, t
from anima_merger.library.copies import Copies
from anima_merger.library.model import LORA_TYPES, FileFormat, LoraType
from anima_merger.library.runs import Run, trigger_words
from anima_merger.library.search import LibraryQuery, search

COLUMNS = (
    N_("Name"),
    N_("Type"),
    N_("Generation"),
    N_("Epochs"),
    N_("Trigger words"),
)  # the format and the folder are in the detail (General, the title)


def column_titles() -> tuple[str, ...]:
    """The titles of the table's columns, in the language of the app."""
    return tuple(t(COLUMNS[index]) for index in range(len(COLUMNS)))


TYPE_NAMES = {
    "character": N_("Character"),
    "style": N_("Style"),
    "concept": N_("Concept"),
    "detail": N_("Detail"),
    "other": N_("Other"),
}
# (label, value) pairs of the filters; the first is "any"
type TypeFilter = LoraType | Literal["none"] | None


def type_name(kind: LoraType) -> str:
    """The name of a type, in the language of the app."""
    return t(TYPE_NAMES[kind])


TYPE_CHOICES: tuple[tuple[str, TypeFilter], ...] = (
    (N_("Any type"), None),
    *((TYPE_NAMES[kind], kind) for kind in LORA_TYPES),
    (N_("No type"), "none"),
)
BLOCK_CHOICES: tuple[tuple[str, int | None], ...] = (
    (N_("Any generation"), None),
    (N_("28 blocks"), 28),
    (N_("40 blocks"), 40),
    (N_("52 blocks"), 52),
)
FORMAT_CHOICES: tuple[tuple[str, FileFormat | None], ...] = (
    (N_("Any format"), None),
    ("kohya", "kohya"),
    ("PEFT", "peft"),
)


@dataclass(frozen=True)
class TableRow:
    key: tuple[Path, str]  # the folder and the name of the training
    cells: tuple[str, ...]  # in the order of COLUMNS
    marks: tuple[str, ...]  # shown next to the name: not readable, made by this app


@dataclass(frozen=True)
class Filters:
    text: str = ""
    lora_type: TypeFilter = None  # a type, "none" (no type), or None for any
    blocks: int | None = None
    file_format: FileFormat | None = None
    folder: str = ""


def _triggers(run: Run) -> str:
    words, source = trigger_words(run.data, run.shown)
    shown = ", ".join(words)
    if source == "user":
        return shown
    return t("{words} (proposed)", words=shown) if words else ""


def _row(run: Run, copies: Copies) -> TableRow:
    shown = run.shown
    marks = []
    if any(copies.others(item.path) for item in run.files):
        marks.append(t("copies in other folders"))
    if shown.problem is not None:
        marks.append(t("not readable"))
    if shown.made_by_app:
        marks.append(t("made by this app"))
    cells = (
        run.name,
        "" if run.data.type is None else t(TYPE_NAMES[run.data.type]),
        "" if shown.blocks is None else str(shown.blocks),
        str(len(run.files)),
        _triggers(run),
    )
    return TableRow((run.folder, run.name), cells, tuple(marks))


def table_rows(runs: Sequence[Run], copies: Copies | None = None) -> tuple[TableRow, ...]:
    known = Copies() if copies is None else copies
    return tuple(_row(run, known) for run in runs)


def filtered(runs: Sequence[Run], filters: Filters) -> tuple[Run, ...]:
    folder = filters.folder.strip()
    query = LibraryQuery(
        text=filters.text,
        lora_type=filters.lora_type,
        blocks=filters.blocks,
        file_format=filters.file_format,
        folder=Path(os.path.normpath(folder)) if folder else None,
    )
    return search(runs, query)
