"""Where the journal of the History is, for the settings the app uses.

The data folder is the one of `ANIMA_MERGER_DATA_DIR`, else the one saved in the settings, else
the default (`default_data_dir`); the journal is `history.jsonl` in it. Nothing is made here:
reading never creates the folder, writing makes it (`cli_history_record`).
"""

from collections.abc import Mapping
from pathlib import Path

from anima_merger.history.journal import journal_file
from anima_merger.runtime.data_dir import check_data_dir, chosen_data_dir, default_data_dir
from anima_merger.runtime.settings import Settings


def journal_path_for(
    settings: Settings, platform: str, environ: Mapping[str, str], home: Path
) -> Path:
    """The journal for these settings. DataDirError when the folder cannot be used."""
    default = default_data_dir(platform, environ, home)
    return journal_file(check_data_dir(chosen_data_dir(environ, settings.data_dir, default)))
