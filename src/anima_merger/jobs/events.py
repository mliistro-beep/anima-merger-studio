"""The events a child `anima-merger --events` writes (see `cli_events`) as typed values.

`parse_stdout_line` never raises: a line that is not exactly one of the known events (plain text,
a traceback, another version, a wrong field) is a `RawLineEvent` the caller can show as it is.

Every text a child can put in an event (`text`, `phase`) is made safe to show after decoding
(`clean_line`: controls, bidi and line separators become `<U+XXXX>`, the length is bounded), so
what the child wrote cannot move the cursor or reorder a log. Events are for display and
progress only: how a job ended is decided by the exit code of the process (see `runner`), never
by an `exit` event, and events after the first `exit` are ignored by the runner.
"""

import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, field_validator

from anima_merger.core.child_output import clean_line

type Stream = Literal["out", "err"]
type Level = Literal["warning", "error"]
type FindingReliability = Literal["certain", "probable", "to_verify"]
MAX_CODE_CHARS = 64  # the codes of `core.safety_types.Code` are far shorter
MAX_GROUP_CHARS = 40  # the groups of `guide.error_groups` are far shorter
type Unit = Literal["items", "bytes"]
EVENT_VERSION = 1  # the "v" of every event; an event of another version is a raw line


def _safe(text: str) -> str:
    return clean_line(text)


def _safe_optional(text: str | None) -> str | None:
    return None if text is None else clean_line(text)


class _Event(BaseModel):
    # Unknown fields are ignored: a newer child may add some. Types are not converted.
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    v: Literal[1] = 1


class LineEvent(_Event):
    """What the command printed: one line on its stdout or stderr."""

    type: Literal["line"] = "line"
    stream: Stream
    text: str

    _safe_text = field_validator("text")(_safe)


class ProgressEvent(_Event):
    """`done` of `total` units of the named phase (`unit`: items, or bytes)."""

    type: Literal["progress"] = "progress"
    phase: str | None
    done: Annotated[int, Field(ge=0)]
    total: Annotated[int, Field(ge=0)]
    unit: Unit = "items"

    _safe_phase = field_validator("phase")(_safe_optional)


class FindingEvent(_Event):
    """One finding of a check or of a finished job: its code names the guide card that explains
    it (`guide.findings`); a code this version does not know simply has no card."""

    type: Literal["finding"] = "finding"
    level: Level
    code: Annotated[str, Field(min_length=1, max_length=MAX_CODE_CHARS, pattern=r"^[a-z0-9_]+$")]
    reliability: FindingReliability
    message: str

    _safe_message = field_validator("message")(_safe)


class ErrorEvent(_Event):
    """The error a command stopped with, by its group: the group names the guide card that
    explains it (`guide.error_groups`); a group this version does not know has no card."""

    type: Literal["error"] = "error"
    group: Annotated[str, Field(min_length=1, max_length=MAX_GROUP_CHARS, pattern=r"^[a-z0-9-]+$")]
    message: str

    _safe_message = field_validator("message")(_safe)


class ExitEvent(_Event):
    """The last event of a run: the exit code the command is about to return."""

    type: Literal["exit"] = "exit"
    code: int


class RawLineEvent(BaseModel):
    """A line that is not an event: text of an older or crashed child, or any line of stderr."""

    model_config = ConfigDict(frozen=True, strict=True)

    type: Literal["raw"] = "raw"
    stream: Stream
    text: str

    _safe_text = field_validator("text")(_safe)


type JobEvent = LineEvent | ProgressEvent | FindingEvent | ErrorEvent | ExitEvent | RawLineEvent

_PARSED = TypeAdapter(
    Annotated[
        LineEvent | ProgressEvent | FindingEvent | ErrorEvent | ExitEvent,
        Field(discriminator="type"),
    ]
)


def parse_stdout_line(text: str) -> JobEvent:
    """The event written on one line of the child's stdout, or a raw `out` line."""
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or type(data.get("v")) is not int:  # bool is not a version
            return RawLineEvent(stream="out", text=text)
        return _PARSED.validate_python(data)
    except (ValueError, RecursionError, ValidationError):
        return RawLineEvent(stream="out", text=text)


def stderr_line(text: str) -> RawLineEvent:
    """A line of the child's real stderr (a traceback, say): always raw, never an event."""
    return RawLineEvent(stream="err", text=text)
