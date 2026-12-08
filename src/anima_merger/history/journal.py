"""`history.jsonl`: the journal of the History in the data folder, read back as untrusted input.

One JSON object per line, each with its version: `{"v": 1, "entry": {...}}` for an operation that
ran, `{"v": 2, "entry": {..., "origin": "added"}}` for a file the user added (version 2, so that
an app older than this kind of entry keeps the line as one of a newer version instead of dropping
it), `{"v": 1, "removed": "<id>"}` when the user takes an entry out of the History. Lines are
only appended, each in one write, so two runs that end together (the window's queue and a
terminal) do not undo each other; a removal never touches the files of the entry.

Reading skips and counts a line it cannot use (damaged, cut short by a crash, written by a newer
version of the app) instead of refusing the whole History. When the journal grows past
`COMPACT_AT` lines or `COMPACT_BYTES` bytes it is rewritten with the newest entries only (at most
`MAX_ENTRIES` and `COMPACT_TARGET_BYTES`; a partial file, then a rename); the lines of a newer
version are kept as they are, so going back to an older app does not erase them. Every change
holds a lock (`journal_lock`), so a rewrite never loses what another run appends. The journal is
private to the user (it lists full paths) and never written through a link.
"""

import contextlib
import json
import os
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from pydantic import ValidationError

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message_t
from anima_merger.core.safe_write import write_text_file
from anima_merger.history.journal_lock import locked
from anima_merger.history.model import HistoryEntry
from anima_merger.i18n import N_
from anima_merger.runtime.data_dir import read_limited_bytes

JOURNAL_FILE_NAME: Final = "history.jsonl"
JOURNAL_SUFFIX: Final = ".jsonl"
JOURNAL_VERSION: Final = 1  # an operation that ran, a removal
ADDED_VERSION: Final = 2  # a file added: the newest version this app reads
MAX_ENTRIES = 10_000  # the newest kept (decision 4 of M4.9)
COMPACT_AT = 11_000  # lines; a margin, so that the rewrite is rare
COMPACT_CHECK_BYTES = 2 * 1024 * 1024  # below this size the lines are not even counted
COMPACT_BYTES = 64 * 1024 * 1024  # past this size the journal is rewritten whatever its lines
COMPACT_TARGET_BYTES = 48 * 1024 * 1024  # the most a rewritten journal keeps
MAX_JOURNAL_BYTES = 512 * 1024 * 1024
MAX_LINE_BYTES = 8 * 1024 * 1024  # an entry of a grid with thousands of files fits

_FILE_MODE: Final = 0o600
_ID = re.compile(r"[0-9a-f]{32}")
_VERSION_FIELD: Final = "v"
_ENTRY_FIELD: Final = "entry"
_REMOVED_FIELD: Final = "removed"
_NEWLINE: Final = b"\n"
_COUNT_CHUNK: Final = 1024 * 1024
_OTHERS_MAY_ACCESS: Final = 0o077
_RENAME = N_(
    "Rename the file to start the History again (the operations and their files are not "
    "touched), or move it to a disk with more room"
)


class HistoryJournalError(AnimaMergerError):
    """The journal cannot be read or written; the message says why and what to do."""


class HistoryCompactionError(HistoryJournalError):
    """The line was appended, but the journal could not be rewritten shorter afterwards."""


@dataclass(frozen=True)
class Journal:
    """The entries of the History, oldest first, and the lines that could not be used:
    `skipped` (damaged or unfinished) and `newer` (written by a newer version of the app)."""

    entries: tuple[HistoryEntry, ...]
    skipped: int = 0
    newer: int = 0


def journal_file(data_dir: Path) -> Path:
    """Where the journal of the History is, in the data folder `data_dir`."""
    return data_dir / JOURNAL_FILE_NAME


def _read_bytes(path: Path) -> bytes | None:
    try:
        raw = read_limited_bytes(path, MAX_JOURNAL_BYTES)
    except OSError as exc:
        raise HistoryJournalError(
            message_t(
                path,
                N_("the History file could not be read ({reason})"),
                N_("Check that it is a regular file you may read"),
                reason=type(exc).__name__,
            )
        ) from exc
    if raw is not None and len(raw) > MAX_JOURNAL_BYTES:
        raise HistoryJournalError(
            message_t(
                path,
                N_("the History file is too big (over {limit} bytes), so it was not read"),
                _RENAME,
                limit=MAX_JOURNAL_BYTES,
            )
        )
    return raw


def _line_object(raw: bytes) -> dict[str, Any] | None:
    if len(raw) > MAX_LINE_BYTES:
        return None
    try:
        data = json.loads(raw.decode("utf-8"))
    except (ValueError, RecursionError):  # UnicodeDecodeError is a ValueError
        return None
    return data if isinstance(data, dict) else None


@dataclass(frozen=True)
class _Line:
    entry: HistoryEntry | None = None
    removed: str | None = None
    newer: bool = False


def _version(data: dict[str, Any]) -> int | None:
    version = data.get(_VERSION_FIELD)
    return version if isinstance(version, int) and not isinstance(version, bool) else None


def _parse_line(raw: bytes) -> _Line | None:
    """What a line says, or None when it cannot be used."""
    data = _line_object(raw)
    if data is None:
        return None
    version = _version(data)
    if version is not None and version > ADDED_VERSION:
        return _Line(newer=True)
    if version not in (JOURNAL_VERSION, ADDED_VERSION) or len(data) != 2:  # noqa: PLR2004 - the version and one field
        return None
    removed = data.get(_REMOVED_FIELD)
    if version == JOURNAL_VERSION and isinstance(removed, str) and _ID.fullmatch(removed):
        return _Line(removed=removed)
    if _ENTRY_FIELD not in data:
        return None
    try:
        entry = HistoryEntry.model_validate(data[_ENTRY_FIELD])
    except ValidationError:
        return None
    return _Line(entry=entry) if _version_of(entry) == version else None


def _lines(raw: bytes) -> Iterator[bytes]:
    """The lines of the file; an unfinished last one (a crash while writing) is given too, and
    fails to parse."""
    parts = raw.split(_NEWLINE)
    if parts and parts[-1] == b"":
        parts.pop()
    yield from (part for part in parts if part.strip())


def _scan(raw: bytes) -> tuple[Journal, tuple[bytes, ...]]:
    """The History in the bytes of the journal, and the lines of a newer version as they are."""
    entries: dict[str, HistoryEntry] = {}
    removed: set[str] = set()
    newer: list[bytes] = []
    skipped = 0
    for raw_line in _lines(raw):
        line = _parse_line(raw_line)
        if line is None:
            skipped += 1
        elif line.newer:
            newer.append(raw_line)
        elif line.removed is not None:
            removed.add(line.removed)
        elif line.entry is not None and line.entry.id not in entries:
            entries[line.entry.id] = line.entry
    kept = tuple(entry for entry in entries.values() if entry.id not in removed)
    return Journal(kept, skipped=skipped, newer=len(newer)), tuple(newer)


def load_journal(path: Path) -> Journal:
    """The History in `path`, or an empty one when the file does not exist."""
    raw = _read_bytes(path)
    return Journal(()) if raw is None else _scan(raw)[0]


def _version_of(entry: HistoryEntry) -> int:
    return ADDED_VERSION if entry.origin == "added" else JOURNAL_VERSION


def _entry_fields(entry: HistoryEntry) -> dict[str, Any]:
    """The line of `entry`: an operation that ran is written without its origin, as before."""
    exclude = None if entry.origin == "added" else {"origin"}
    return {_ENTRY_FIELD: entry.model_dump(mode="json", exclude=exclude)}


def _encoded(fields: dict[str, Any], version: int = JOURNAL_VERSION) -> bytes:
    """One line of the journal. ASCII only: a path with bytes that are not UTF-8 is kept as
    escapes, so it reads back the same."""
    data = {_VERSION_FIELD: version, **fields}
    text = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return text.encode("ascii") + _NEWLINE


def _link_error(path: Path) -> HistoryJournalError:
    return HistoryJournalError(
        message_t(
            path,
            N_("the History file is a link, and the app does not write through links"),
            N_("Replace the link with a real file (a copy of the file it points to)"),
        )
    )


def _write_error(path: Path, exc: OSError) -> HistoryJournalError:
    return HistoryJournalError(
        message_t(
            path,
            N_("the History file could not be written ({reason})"),
            N_("Check that the data folder is on a disk you may write, with some free space"),
            reason=type(exc).__name__,
        )
    )


@contextlib.contextmanager
def _opened_for_append(path: Path) -> Iterator[int]:
    if path.is_symlink():
        raise _link_error(path)
    flags = os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(path, flags, _FILE_MODE)
    except OSError as exc:
        raise _write_error(path, exc) from exc
    try:
        try:
            _make_private(descriptor)
        except OSError as exc:  # for example a file of another user, writable by the group
            raise _write_error(path, exc) from exc
        yield descriptor
    finally:
        os.close(descriptor)


def _make_private(descriptor: int) -> None:
    """A journal made by hand or restored from a backup may be readable by others: it lists full
    paths, so it is made private again (where the system has file modes)."""
    if not hasattr(os, "fchmod"):  # pragma: no cover - Windows before Python 3.13
        return
    if os.fstat(descriptor).st_mode & _OTHERS_MAY_ACCESS:
        os.fchmod(descriptor, _FILE_MODE)


def _ends_unfinished(descriptor: int) -> bool:
    """True when the file does not end with a line break (a run died while writing)."""
    if os.fstat(descriptor).st_size == 0:
        return False
    os.lseek(descriptor, -1, os.SEEK_END)
    return os.read(descriptor, 1) != _NEWLINE


def _write_all(descriptor: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(descriptor, view)
        view = view[written:]


def _append_line(path: Path, line: bytes) -> int:
    """Append `line` and return the size of the file after it."""
    with _opened_for_append(path) as descriptor:
        try:
            if _ends_unfinished(descriptor):
                line = _NEWLINE + line
            _write_all(descriptor, line)
            return os.fstat(descriptor).st_size
        except OSError as exc:
            raise _write_error(path, exc) from exc


def _newest_lines(lines: Iterable[bytes], budget: int, limit: int) -> list[bytes]:
    """The newest `lines` (oldest first) that fit in `limit` lines and `budget` bytes."""
    kept: list[bytes] = []
    for line in reversed(list(lines)):
        if len(kept) >= limit or len(line) > budget:
            break
        kept.append(line)
        budget -= len(line)
    return kept[::-1]


def _shortened(raw: bytes) -> bytes:
    """The journal with the newest entries only, removals applied, damaged lines left out and the
    lines of a newer version kept first, as they are. At most `MAX_ENTRIES` lines in all (below
    `COMPACT_AT`, so the next append does not rewrite it again) and `COMPACT_TARGET_BYTES`."""
    history, newer = _scan(raw)
    with_newline = (line + _NEWLINE for line in newer)
    kept_newer = _newest_lines(with_newline, COMPACT_TARGET_BYTES, MAX_ENTRIES)
    budget = COMPACT_TARGET_BYTES - sum(map(len, kept_newer))
    encoded = (_encoded(_entry_fields(e), _version_of(e)) for e in history.entries)
    kept = _newest_lines(encoded, budget, MAX_ENTRIES - len(kept_newer))
    return b"".join((*kept_newer, *kept))


def _compaction_error(path: Path, reason: str) -> HistoryCompactionError:
    return HistoryCompactionError(
        message_t(
            path, N_("the History file could not be shortened ({reason})"), _RENAME, reason=reason
        )
    )


def _compact(path: Path) -> None:
    """Rewrite the journal shorter (`_shortened`)."""
    try:
        raw = _read_bytes(path)
    except HistoryJournalError as exc:
        raise _compaction_error(path, str(exc)) from exc
    text = _shortened(raw or b"").decode("utf-8")  # every kept line was read as UTF-8
    try:
        write_text_file(text, path, suffix=JOURNAL_SUFFIX, overwrite=True, mode=_FILE_MODE)
    except AnimaMergerError as exc:
        raise _compaction_error(path, str(exc)) from exc


def _line_count_over(path: Path, limit: int) -> bool:
    """True when the journal has more than `limit` lines; read in chunks, not held in memory."""
    count = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_COUNT_CHUNK):
            count += chunk.count(_NEWLINE)
            if count > limit:
                return True
    return False


def _needs_compaction(path: Path, size: int) -> bool:
    if size > COMPACT_BYTES:
        return True
    if size < COMPACT_CHECK_BYTES:
        return False
    try:
        return _line_count_over(path, COMPACT_AT)
    except OSError as exc:
        raise _compaction_error(path, type(exc).__name__) from exc


def _append(path: Path, fields: dict[str, Any], version: int = JOURNAL_VERSION) -> None:
    """Append one line, then rewrite the journal shorter when it grew too long, holding the lock.
    HistoryJournalError when the line was not written, HistoryCompactionError when only the
    rewrite failed (the line is in the journal)."""
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(locked(path))
        except OSError as exc:  # the lock file could not be opened
            raise _write_error(path, exc) from exc
        size = _append_line(path, _encoded(fields, version))
        if _needs_compaction(path, size):
            _compact(path)


def append_entry(path: Path, entry: HistoryEntry) -> None:
    """Add `entry` at the end of the journal (the folder is made when missing)."""
    _append(path, _entry_fields(entry), _version_of(entry))


def remove_entry(path: Path, entry_id: str) -> None:
    """Take the entry `entry_id` out of the History; its files are not touched."""
    if _ID.fullmatch(entry_id) is None:
        raise ValueError(f"not the id of a History entry: {entry_id!r}")
    _append(path, {_REMOVED_FIELD: entry_id})
