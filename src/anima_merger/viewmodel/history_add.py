"""Add files to the History from the window, and read the files the LoRA Library knows (no Qt).

Both look at the disk (the settings, the Library index, the files), so the pages call them off
the window's thread. The journal and the index are found like the command line finds them: the
data folder of the variable, else of the settings, else the default. Adding makes the data folder
(private) when it is missing; a Library that cannot be read is said, and the files are then
looked for only beside the file read and in the folders the page gives.
"""

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger import __version__
from anima_merger.cli_format import safe_text
from anima_merger.core.errors import AnimaMergerError
from anima_merger.history.add_file import AddOutcome, add_files
from anima_merger.history.location import journal_path_for
from anima_merger.i18n import t, tn
from anima_merger.library.index_file import index_path_for, load_index
from anima_merger.library.named_files import KnownFile, known_files
from anima_merger.runtime.data_dir import DATA_DIR_ENV
from anima_merger.runtime.settings import Settings, load_settings

_PRIVATE_MODE: Final = 0o700


@dataclass(frozen=True)
class AddReport:
    outcomes: tuple[AddOutcome, ...]
    library_problem: str  # why the Library could not be used, or ""


def _settings(settings_path: Path) -> Settings:
    return Settings() if os.environ.get(DATA_DIR_ENV) else load_settings(settings_path)


def library_known(settings_path: Path) -> tuple[tuple[KnownFile, ...], str]:
    """The files of the LoRA Library index, and why it could not be read ("" when it could)."""
    try:
        path = index_path_for(_settings(settings_path), sys.platform, os.environ, Path.home())
        return known_files(load_index(path)), ""
    except (AnimaMergerError, OSError) as exc:
        return (), t(
            "The LoRA Library could not be read ({reason}), so the models are looked for only "
            "beside the file and in the folders of the page.",
            reason=safe_text(str(exc)),
        )


def add_to_history(settings_path: Path, paths: Sequence[Path]) -> AddReport:
    """Add the files at `paths` to the History. AnimaMergerError (the settings, the data folder)
    or HistoryJournalError (the journal) when the History cannot be written."""
    journal = journal_path_for(_settings(settings_path), sys.platform, os.environ, Path.home())
    try:
        journal.parent.mkdir(mode=_PRIVATE_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        raise AnimaMergerError(
            t(
                "The data folder {folder} cannot be made ({reason}). Check that its parent "
                "folder exists and can be written.",
                folder=safe_text(str(journal.parent)),
                reason=exc.strerror or type(exc).__name__,
            )
        ) from exc
    known, problem = library_known(settings_path)
    outcomes = add_files(journal, paths, known=known, app_version=__version__)
    return AddReport(outcomes, problem)


def added_text(outcomes: Sequence[AddOutcome]) -> str:
    """What happened to the files chosen, one sentence per kind; "" when none was chosen."""
    added = sum(1 for outcome in outcomes if outcome.status == "added")
    already = sum(1 for outcome in outcomes if outcome.status == "already")
    refused = [safe_text(outcome.text) for outcome in outcomes if outcome.status == "refused"]
    parts = []
    if added:
        parts.append(
            tn(
                "{count} file was added to the History.",
                "{count} files were added to the History.",
                added,
            )
        )
    if already:
        parts.append(
            tn(
                "{count} file was in the History already.",
                "{count} files were in the History already.",
                already,
            )
        )
    if refused:
        parts.append(t("Not added: {reasons}", reasons=" ".join(refused)))
    return " ".join(parts)
