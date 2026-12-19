"""Writes a small JSON file of the user's own lists beside the settings file (no Qt)."""

import json
from pathlib import Path
from typing import Final

from pydantic import BaseModel

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message_t
from anima_merger.core.safe_write import write_text_file
from anima_merger.i18n import N_

_FOLDER_MODE: Final = 0o700
_FILE_MODE: Final = 0o600  # private: it names files or choices of the user


def save_private_json(path: Path, content: BaseModel, error: type[AnimaMergerError]) -> None:
    """Write `content` to `path` (a partial file, then a rename), making its folder when needed.
    `error` is raised when the folder cannot be made, SafeWriteError when the file cannot."""
    try:
        path.parent.mkdir(mode=_FOLDER_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        problem = N_("the folder of this file could not be created ({reason})")
        advice = N_("Check that the folder above it is writable")
        raise error(message_t(path, problem, advice, reason=type(exc).__name__)) from exc
    text = json.dumps(content.model_dump(mode="json"), indent=2, ensure_ascii=False)
    write_text_file(text + "\n", path, suffix=path.suffix, overwrite=True, mode=_FILE_MODE)
