"""`search`: the trainings of the Library that match some words and filters.

Each word must appear (letter case ignored) in what is shown of a training: its name, the title
and the name of its files, the trigger words in force, the tags of the captions and the user's
tags, the type and the note. The filters look at the training: its type (`none` for no type
yet), and at the file it shows: the generation (blocks), the file format; and the folder: the
training's folder is that folder or inside it.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from anima_merger.library.model import FileFormat, LoraType
from anima_merger.library.runs import Run, trigger_words


@dataclass(frozen=True)
class LibraryQuery:
    text: str = ""
    lora_type: LoraType | Literal["none"] | None = None
    blocks: int | None = None
    file_format: FileFormat | None = None
    folder: Path | None = None


def _haystack(run: Run) -> str:
    shown = run.shown
    words, _ = trigger_words(run.data, shown)
    parts = [
        run.name,
        shown.title or "",
        *(item.name for item in run.files),
        *words,
        *(tag.tag for tag in shown.tags),
        *run.data.tags,
        run.data.type or "",
        run.data.note,
    ]
    return "\n".join(parts).casefold()


def _matches(run: Run, query: LibraryQuery, words: list[str]) -> bool:
    if query.lora_type == "none" and run.data.type is not None:
        return False
    if query.lora_type not in (None, "none") and run.data.type != query.lora_type:
        return False
    if query.blocks is not None and run.shown.blocks != query.blocks:
        return False
    if query.file_format is not None and run.shown.file_format != query.file_format:
        return False
    if query.folder is not None and not (
        run.folder == query.folder or query.folder in run.folder.parents
    ):
        return False
    haystack = _haystack(run) if words else ""
    return all(word in haystack for word in words)


def search(runs: Iterable[Run], query: LibraryQuery) -> tuple[Run, ...]:
    """The runs that match `query`, in the order given."""
    words = query.text.casefold().split()
    return tuple(run for run in runs if _matches(run, query, words))
