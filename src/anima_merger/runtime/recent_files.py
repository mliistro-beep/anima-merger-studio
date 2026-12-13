"""The last model files the user chose, for the Recent button of the model fields (no Qt).

They are kept in `recent.json`, beside the settings file and apart from it (decision of
2026-12-13): the list is only a convenience, and a damaged one never touches the settings. It
holds paths only, stays on this computer, and is read back as untrusted input. A list that cannot
be read is told and left as it is until the user clears it.
"""

import json
import os
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message_t
from anima_merger.core.safe_write import write_text_file
from anima_merger.i18n import N_, t
from anima_merger.runtime.data_dir import read_limited_bytes
from anima_merger.runtime.settings import AbsolutePath, validation_problems

RecentKind = Literal["checkpoint", "lora"]

RECENT_FILE_NAME: Final = "recent.json"
RECENT_VERSION: Final = 1
MAX_RECENT: Final = 10
_MAX_BYTES: Final = 1_048_576
_SUFFIX: Final = ".json"
_FOLDER_MODE: Final = 0o700
_FILE_MODE: Final = 0o600  # it names files of the user: private
_FIELDS: Final[dict[RecentKind, str]] = {"checkpoint": "checkpoints", "lora": "loras"}
_CLEAR = N_("Clear the recent files (in the Settings) to start a new list; no model is touched")


class RecentFilesError(AnimaMergerError):
    """The list of the recent files cannot be read or written; the message says what to do."""


class RecentFiles(BaseModel):
    """The last files chosen of each kind, newest first."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    version: Literal[1] = RECENT_VERSION
    checkpoints: tuple[AbsolutePath, ...] = Field(default=(), max_length=MAX_RECENT)
    loras: tuple[AbsolutePath, ...] = Field(default=(), max_length=MAX_RECENT)

    @field_validator("checkpoints", "loras")
    @classmethod
    def _once_each(cls, value: tuple[Path, ...]) -> tuple[Path, ...]:
        if len(set(value)) != len(value):
            raise ValueError(t("a file is listed more than once"))
        return value

    def of(self, kind: RecentKind) -> tuple[Path, ...]:
        return self.checkpoints if kind == "checkpoint" else self.loras


def recent_files_path(settings_path: Path) -> Path:
    """The file of the list: beside the settings file."""
    return settings_path.with_name(RECENT_FILE_NAME)


def load_recent(path: Path) -> RecentFiles:
    """The list in `path`, empty when there is no file."""
    try:
        raw = read_limited_bytes(path, _MAX_BYTES)
    except OSError as exc:
        problem = N_("the list of the recent files could not be read ({reason})")
        raise RecentFilesError(message_t(path, problem, _CLEAR, reason=type(exc).__name__)) from exc
    if raw is None:
        return RecentFiles()
    if len(raw) > _MAX_BYTES:
        raise RecentFilesError(
            message_t(path, N_("the list of the recent files is too big to be read"), _CLEAR)
        )
    try:
        return RecentFiles.model_validate_json(raw)
    except ValidationError as exc:
        problem = N_("the list of the recent files is not valid ({problems})")
        raise RecentFilesError(
            message_t(path, problem, _CLEAR, problems=validation_problems(exc))
        ) from exc


def remember_file(path: Path, kind: RecentKind, file: Path) -> None:
    """Put `file` first among the recent files of `kind`; the oldest over the limit goes away.
    A list that cannot be read is never replaced: the error of `load_recent` is raised."""
    recent = load_recent(path)
    whole = Path(os.path.abspath(file))
    known = recent.of(kind)
    if known[:1] == (whole,):
        return
    files = (whole, *(item for item in known if item != whole))[:MAX_RECENT]
    try:
        changed = RecentFiles.model_validate({**dict(recent), _FIELDS[kind]: files})
    except ValidationError as exc:
        raise RecentFilesError(
            message_t(
                whole,
                N_("this file cannot be kept among the recent files ({problems})"),
                N_("Rename it or its folder to have it there; it can be used all the same"),
                problems=validation_problems(exc),
            )
        ) from exc
    _save(path, changed)


def clear_recent(path: Path) -> None:
    """Empty the list, also one that cannot be read; the model files are not touched."""
    if os.path.lexists(path):
        _save(path, RecentFiles())


def _save(path: Path, recent: RecentFiles) -> None:
    try:
        path.parent.mkdir(mode=_FOLDER_MODE, parents=True, exist_ok=True)
    except OSError as exc:
        problem = N_("the folder of the recent files could not be created ({reason})")
        advice = N_("Check that the folder above it is writable")
        raise RecentFilesError(message_t(path, problem, advice, reason=type(exc).__name__)) from exc
    text = json.dumps(recent.model_dump(mode="json"), indent=2, ensure_ascii=False)
    write_text_file(text + "\n", path, suffix=_SUFFIX, overwrite=True, mode=_FILE_MODE)
