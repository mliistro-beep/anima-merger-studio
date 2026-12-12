"""The trigger words the Preview page proposes for a LoRA (no Qt).

Words the user wrote for the file in the LoRA Library come first (`found_triggers`), even none:
that is the user's own choice. Otherwise they are the "likely triggers" of its training metadata
(`core.compat_prompt.likely_triggers`): a tag found in almost every caption that also appears in
the name of the file, of the output or of a dataset folder. That is a guess (probabile): nothing
in a file says which tag the author meant, and a LoRA can have none. The page fills the field
only while it is empty and the user can change it. Only the header is read.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.compat_prompt import likely_triggers
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import read_header
from anima_merger.library.model import LibraryIndex
from anima_merger.library.runs import data_in_force, file_record_of, run_of
from anima_merger.viewmodel.library_state import read_library
from anima_merger.viewmodel.preview_prompt import SEPARATOR


@dataclass(frozen=True)
class FoundTriggers:
    words: tuple[str, ...]
    from_library: bool  # written by the user in the LoRA Library
    library_unread: bool = False  # the Library could not be read: the words are the file's


def suggested_triggers(path: str) -> tuple[str, ...]:
    """The likely trigger words of the LoRA at `path`; none when the file cannot be read."""
    if not path.strip():
        return ()
    try:
        header = read_header(Path(path.strip()))
    except (AnimaMergerError, OSError):
        return ()
    return likely_triggers(header)


def triggers_text(words: tuple[str, ...]) -> str:
    """The words as the field shows them."""
    return SEPARATOR.join(words)


class LibraryUnreadable(Exception):
    """The Library cannot be read now (its page says why); the words come from the file."""


def _indexed(index: LibraryIndex, path: str) -> Path | None:
    """The path under which the index lists the file `path` (it may list it through a link).
    Only files of the same name are compared by their real path: few, whatever the Library."""
    given = Path(os.path.abspath(path.strip()))
    if any(item.path == given for item in index.files):
        return given
    try:
        real = given.resolve()
        return next(
            (
                item.path
                for item in index.files
                if item.path.name == given.name and item.path.resolve() == real
            ),
            None,
        )
    except (OSError, RuntimeError):  # a link loop: such a path is not in the Library
        return None


def library_triggers(path: str, settings_path: Path) -> tuple[str, ...] | None:
    """The trigger words the user wrote in the LoRA Library for the file at `path`; None when the
    Library has none for it (no folders, the file is not in it, or the words are the proposed
    ones). LibraryUnreadable when the Library cannot be read."""
    if not path.strip():
        return None
    try:
        state = read_library(settings_path)
    except (AnimaMergerError, OSError) as exc:
        raise LibraryUnreadable(str(exc)) from exc
    listed = _indexed(state.index, path) if state.folders else None
    run = None if listed is None else run_of(state.index, listed)
    if run is None or listed is None:
        return None
    record = file_record_of(state.index, listed)
    return data_in_force(run.data, None if record is None else record.data).triggers


def found_triggers(path: str, settings_path: Path) -> FoundTriggers:
    """The words of the Library for the file, else those proposed from its metadata."""
    try:
        words = library_triggers(path, settings_path)
    except LibraryUnreadable:
        return FoundTriggers(suggested_triggers(path), from_library=False, library_unread=True)
    if words is not None:
        return FoundTriggers(words, from_library=True)
    return FoundTriggers(suggested_triggers(path), from_library=False)
