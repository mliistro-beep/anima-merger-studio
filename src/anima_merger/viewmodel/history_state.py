"""The History as the window shows it: the journal read off the window's thread, newest first.

The journal is found like the command line finds it (the data folder of the variable, else of
the settings, else the default) and read only: showing the History never creates the file or its
folder. Removing entries appends one removal line each; the files of the entries are never
touched.
"""

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.history.journal import load_journal, remove_entry
from anima_merger.history.location import journal_path_for
from anima_merger.history.model import HistoryEntry
from anima_merger.i18n import tn
from anima_merger.runtime.data_dir import DATA_DIR_ENV
from anima_merger.runtime.settings import Settings, load_settings


@dataclass(frozen=True)
class HistoryState:
    """The entries, newest first, the lines of the journal that were not used, and its path."""

    entries: tuple[HistoryEntry, ...]
    skipped: int
    newer: int
    path: Path


def read_history(settings_path: Path) -> HistoryState:
    """The History for the settings in `settings_path`. AnimaMergerError when the settings, the
    data folder or the journal cannot be used (the message says what to do)."""
    environ = os.environ
    settings = Settings() if environ.get(DATA_DIR_ENV) else load_settings(settings_path)
    path = journal_path_for(settings, sys.platform, environ, Path.home())
    journal = load_journal(path)
    entries = tuple(reversed(journal.entries))
    return HistoryState(entries, skipped=journal.skipped, newer=journal.newer, path=path)


def note_lines(state: HistoryState) -> tuple[str, ...]:
    """What to tell under the list about the lines of the journal that were not used."""
    lines = []
    if state.skipped:
        lines.append(
            tn(
                "{count} line of the History file could not be read (damaged, or cut short when "
                "a run was stopped) and was skipped; the other entries are shown.",
                "{count} lines of the History file could not be read (damaged, or cut short when "
                "a run was stopped) and were skipped; the other entries are shown.",
                state.skipped,
            )
        )
    if state.newer:
        lines.append(
            tn(
                "{count} line was written by a newer version of the app and is not shown: "
                "update the app to see it.",
                "{count} lines were written by a newer version of the app and are not shown: "
                "update the app to see them.",
                state.newer,
            )
        )
    return tuple(lines)


def remove_entries(path: Path, entry_ids: Sequence[str]) -> None:
    """Take the entries out of the History in `path`; their files are not touched.
    HistoryJournalError when the journal cannot be written."""
    for entry_id in entry_ids:
        remove_entry(path, entry_id)
