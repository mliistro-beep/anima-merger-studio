"""Search the History: filters, a text to look for, one entry by its id.

The text is looked for, case ignored, in the id, the command line, the folder, the paths of the
sources and of the written files, the hashes and the error. Results come newest first.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from anima_merger.core.errors import AnimaMergerError
from anima_merger.history.model import HistoryEntry, Origin, Outcome
from anima_merger.i18n import N_, t

MIN_ID_CHARS: Final = 4
_HEX = re.compile(r"[0-9a-f]+")
_FIND_IDS = N_(
    "The ids are in the first column of 'anima-merger history list'; the first characters are "
    "enough when only one entry starts with them"
)


class UnknownHistoryId(AnimaMergerError):
    """No entry of the History has the id the user gave."""


class AmbiguousHistoryId(AnimaMergerError):
    """More than one entry starts with what the user gave."""


@dataclass(frozen=True)
class HistoryQuery:
    """What to keep: entries with this outcome, of this command, of this origin (ran, or added
    from a file), holding this text."""

    text: str = ""
    outcome: Outcome | None = None
    command: str | None = None
    origin: Origin | None = None


def _texts(entry: HistoryEntry) -> Iterable[str]:
    yield entry.id
    yield from entry.args
    yield str(entry.cwd)
    for source in entry.sources:
        yield str(source.path)
        if source.sha256 is not None:
            yield source.sha256
    yield from (str(output.path) for output in entry.outputs)
    if entry.error is not None:
        yield entry.error


def _matches(entry: HistoryEntry, query: HistoryQuery, text: str) -> bool:
    if query.outcome is not None and entry.outcome != query.outcome:
        return False
    if query.command is not None and entry.command != query.command:
        return False
    if query.origin is not None and entry.origin != query.origin:
        return False
    return not text or any(text in part.casefold() for part in _texts(entry))


def search(
    entries: Sequence[HistoryEntry], query: HistoryQuery, *, limit: int = 0
) -> tuple[HistoryEntry, ...]:
    """The entries that match `query`, newest first; at most `limit` of them (0: all)."""
    text = query.text.strip().casefold()
    found = tuple(e for e in reversed(entries) if _matches(e, query, text))
    return found[:limit] if limit > 0 else found


def find_entry(entries: Sequence[HistoryEntry], given: str) -> HistoryEntry:
    """The entry whose id is `given` or starts with it (case ignored, at least
    `MIN_ID_CHARS` characters). UnknownHistoryId or AmbiguousHistoryId otherwise."""
    start = given.strip().casefold()
    if len(start) < MIN_ID_CHARS or _HEX.fullmatch(start) is None:
        raise UnknownHistoryId(
            t(
                "{given} is not the id of a History entry: an id is made of the digits 0-9 "
                "and the letters a-f, and at least {count} of them are needed. {advice}",
                given=repr(given),
                count=MIN_ID_CHARS,
                advice=t(_FIND_IDS),
            )
        )
    found = [entry for entry in entries if entry.id.startswith(start)]
    if not found:
        raise UnknownHistoryId(
            t(
                "no entry of the History has the id {given}. {advice}",
                given=repr(given),
                advice=t(_FIND_IDS),
            )
        )
    if len(found) > 1:
        raise AmbiguousHistoryId(
            t(
                "{count} entries of the History start with {given}: give more characters of the id",
                count=len(found),
                given=repr(given),
            )
        )
    return found[0]
