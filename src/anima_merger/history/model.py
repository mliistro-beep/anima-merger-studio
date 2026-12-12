"""One entry of the History: an operation that ran, how it ended, what it read and wrote.

An entry is written by the command itself when it ends (`cli_history_record`), so the jobs of the
window are recorded too. Paths are full paths: the journal stays in the app's data folder and
never goes into a shared file. Every value read back is untrusted, so lengths, counts and
characters are bounded here.
"""

import math
import re
import secrets
from datetime import datetime
from typing import Annotated, Final, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from anima_merger.core.run_notes import MAX_NOTES
from anima_merger.i18n import t
from anima_merger.runtime.settings import AbsolutePath

type Outcome = Literal["finished", "failed", "cancelled"]
# "run": the command recorded itself when it ended; "added": a file the user added to the History
# (made before the History, or by another program), with no command run
type Origin = Literal["run", "added"]
OUTCOMES: Final = ("finished", "failed", "cancelled")

MAX_ARGS: Final = 2000
MAX_ARG_CHARS: Final = 8192
MAX_COMMAND_CHARS: Final = 40
MAX_ERROR_CHARS: Final = 4000
MAX_OUTPUTS: Final = MAX_NOTES
MAX_SOURCES: Final = 1000
MAX_VERSION_CHARS: Final = 64
MAX_DURATION_S: Final = 10 * 365 * 24 * 3600.0  # ten years: anything above is a broken clock

EXIT_FINISHED: Final = 0
EXIT_CANCELLED: Final = 130

_ID = re.compile(r"[0-9a-f]{32}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_COMMAND = re.compile(r"[a-z][a-z-]*")
_STRICT = ConfigDict(frozen=True, extra="forbid")


def new_entry_id() -> str:
    """A new random id: 32 lowercase hex digits."""
    return secrets.token_hex(16)


def outcome_of(exit_code: int) -> Outcome:
    """How a run ended, from its exit code: 0 finished, 130 cancelled (Ctrl+C), else failed."""
    if exit_code == EXIT_FINISHED:
        return "finished"
    if exit_code == EXIT_CANCELLED:
        return "cancelled"
    return "failed"


def _no_nul(value: str) -> str:
    if "\x00" in value:
        raise ValueError(t("it has a NUL character"))
    return value


Arg = Annotated[str, Field(max_length=MAX_ARG_CHARS), AfterValidator(_no_nul)]


class HistoryFile(BaseModel):
    """A file the operation wrote, with its size when it was written (None: not known)."""

    model_config = _STRICT

    path: AbsolutePath
    size: int | None = Field(default=None, ge=0)


class HistorySource(BaseModel):
    """A model the operation read, with its SHA-256 from the recipe of the output, or None."""

    model_config = _STRICT

    path: AbsolutePath
    sha256: str | None = None

    @field_validator("sha256")
    @classmethod
    def _hex_digest(cls, value: str | None) -> str | None:
        if value is not None and _SHA256.fullmatch(value) is None:
            raise ValueError(t("it must be 64 lowercase hex digits"))
        return value


class HistoryEntry(BaseModel):
    """One operation: its command line, when it ran, how it ended, what it read and wrote."""

    model_config = _STRICT

    id: str
    command: str = Field(max_length=MAX_COMMAND_CHARS)
    args: tuple[Arg, ...] = Field(min_length=1, max_length=MAX_ARGS)
    cwd: AbsolutePath
    started: datetime
    duration_s: float = Field(ge=0.0, le=MAX_DURATION_S)
    outcome: Outcome
    exit_code: int = Field(ge=0, le=255)
    error: str | None = Field(default=None, max_length=MAX_ERROR_CHARS)
    outputs: tuple[HistoryFile, ...] = Field(default=(), max_length=MAX_OUTPUTS)
    outputs_dropped: int = Field(default=0, ge=0)
    sources: tuple[HistorySource, ...] = Field(default=(), max_length=MAX_SOURCES)
    app_version: str = Field(min_length=1, max_length=MAX_VERSION_CHARS)
    origin: Origin = "run"

    @field_validator("id")
    @classmethod
    def _hex_id(cls, value: str) -> str:
        if _ID.fullmatch(value) is None:
            raise ValueError(t("it must be 32 lowercase hex digits"))
        return value

    @field_validator("command")
    @classmethod
    def _command_name(cls, value: str) -> str:
        if _COMMAND.fullmatch(value) is None:
            raise ValueError(t("it must be the name of a command of the app"))
        return value

    @field_validator("started")
    @classmethod
    def _with_time_zone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError(t("it must say its time zone"))
        return value

    @field_validator("duration_s")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError(t("it must be a number"))
        return value

    @model_validator(mode="after")
    def _command_first(self) -> Self:
        if self.args[0] != self.command:
            raise ValueError(t("the first argument must be the command"))
        return self
