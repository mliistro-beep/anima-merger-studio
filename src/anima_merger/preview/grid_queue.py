"""The queue file of `anima-merger grid --queue`: one grid per line.

A line holds the options of `grid` without the words `anima-merger grid`, split like a shell
splits it (`shlex`: quotes group words; a `#` after a space, outside quotes, starts a comment);
blank lines and comments are ignored. The file is written by the user, so it is read as
untrusted text: a regular file of at
most `MAX_QUEUE_BYTES` read without following a link (`merge_job.read_job_bytes`), UTF-8, no
control or invisible character in a line, and at most `MAX_QUEUE_LINES` grids in all the files
given. Every error names the file and the line. Standard library plus the typed errors only.
"""

import shlex
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.escape import is_plain
from anima_merger.core.messages import message
from anima_merger.preview.grid_axes import MAX_QUEUE_LINES
from anima_merger.preview.merge_job import MergeJobError, read_job_bytes

MAX_QUEUE_BYTES = 1024 * 1024
_COMMAND_WORDS = ("grid", "anima-merger")
_BOM = "﻿"
_READ_ADVICE = "Check the name and that it is a plain text file (not a link or a folder)"
_LIMIT_ADVICE = "Split the grids into two queue files and run the second after the first"


class QueueError(AnimaMergerError):
    """The queue cannot be used; the message names the file and the line and says what to do."""


@dataclass(frozen=True)
class QueueLine:
    """One grid of a queue: where it was written, and its words."""

    file: str
    number: int
    arguments: tuple[str, ...]

    @property
    def where(self) -> str:
        return f"{self.file}, line {self.number}"


def _fail(name: str, number: int, problem: str) -> QueueError:
    return QueueError(f"{name}, line {number}: {problem}")


def _without_comment(line: str) -> str:
    """`line` up to a comment: a `#` at the start or after whitespace, outside quotes (a `#` in
    the middle of a word, or inside quotes, is text)."""
    quote = ""
    escaped = False
    for position, char in enumerate(line):
        if escaped:
            escaped = False
        elif char == "\\" and quote != "'":
            escaped = True
        elif quote:
            quote = "" if char == quote else quote
        elif char in "'\"":
            quote = char
        elif char == "#" and (position == 0 or line[position - 1].isspace()):
            return line[:position]
    return line


def _words(name: str, number: int, line: str) -> tuple[str, ...]:
    if not is_plain(line.replace("\t", " ")):
        raise _fail(
            name,
            number,
            "the line holds a control or invisible character. Retype the line (a copy from a "
            "web page can bring such characters)",
        )
    try:
        words = shlex.split(_without_comment(line))
    except ValueError:
        raise _fail(
            name,
            number,
            "a quote is not closed, or the line ends with a backslash. Close the quote or "
            "remove the backslash",
        ) from None
    if words and words[0] in _COMMAND_WORDS:
        raise _fail(
            name,
            number,
            "write the options without 'anima-merger grid', for example "
            '--model a.safetensors --prompt "a cat" --x seed=1,2 --out folder',
        )
    return tuple(words)


def parse_queue_text(text: str, name: str, *, already: int = 0) -> tuple[QueueLine, ...]:
    """The grids of the text of the file `name`; `already` is the number of grids of the files
    before it (the limit counts them all). QueueError names the line."""
    found: list[QueueLine] = []
    for number, raw in enumerate(text.removeprefix(_BOM).split("\n"), 1):
        words = _words(name, number, raw.removesuffix("\r"))
        if not words:
            continue
        if already + len(found) >= MAX_QUEUE_LINES:
            raise _fail(
                name,
                number,
                f"a queue holds at most {MAX_QUEUE_LINES} grids, and this is one more. "
                + _LIMIT_ADVICE,
            )
        found.append(QueueLine(name, number, words))
    return tuple(found)


def _read(path: Path) -> str:
    try:
        data = read_job_bytes(path, MAX_QUEUE_BYTES, "the queue file", _READ_ADVICE)
    except MergeJobError as error:
        raise QueueError(str(error)) from error
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        raise QueueError(
            message(path, "the queue file is not UTF-8 text", "Save it as UTF-8 and try again")
        ) from None


def read_queue_files(paths: Sequence[Path]) -> tuple[QueueLine, ...]:
    """The grids of the queue files, in the order of the files and of the lines; QueueError when
    a file cannot be used, a line is not valid, or there is no grid at all."""
    lines: list[QueueLine] = []
    for path in paths:
        lines += parse_queue_text(_read(path), str(path), already=len(lines))
    if not lines:
        raise QueueError(
            "The queue holds no grid. Write one grid per line, with the options of 'grid' "
            "(and --out) but without 'anima-merger grid'; blank lines and lines that start "
            "with # are ignored"
        )
    return tuple(lines)
