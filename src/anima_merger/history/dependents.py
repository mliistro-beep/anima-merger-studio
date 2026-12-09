"""Which operations of the History used a file as a source (no Qt).

Asked before a file goes to the trash: a model that served to make a file of this app is then
said. A source is matched by its SHA-256 when both the file and the entry know it (certo: the same
bytes, wherever the file is now); when one of them does not, by the same path (probabile: another
file may have taken that path since). Two different hashes are two different files, even at the
same path. Only finished operations count; their files that are still there are named, newest
first, and those whose files are all gone (or leave with the same trash) are counted apart.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from anima_merger.history.model import HistoryEntry, HistorySource
from anima_merger.library.named_files import KnownFile, Reliability


@dataclass(frozen=True)
class SourceUse:
    """A file and what was made with it: the files still there, newest first, and how many
    operations left no file; `reliability` is the weakest of its matches."""

    path: Path
    made: tuple[Path, ...]
    gone: int
    reliability: Reliability


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _match(source: HistorySource, file: KnownFile) -> Reliability | None:
    """How sure it is that `source` is `file`, or None when it is not."""
    if source.sha256 is not None and file.sha256 is not None:
        return "certo" if source.sha256 == file.sha256 else None
    return "probabile" if source.path == file.path else None


def _use_of(
    file: KnownFile,
    entries: Sequence[HistoryEntry],
    leaving: frozenset[Path],
    exists: Callable[[Path], bool],
) -> SourceUse | None:
    made: dict[Path, None] = {}
    gone = 0
    matches: set[Reliability] = set()
    for item in entries:
        found = {match for source in item.sources if (match := _match(source, file)) is not None}
        if not found:
            continue
        matches |= found
        there = [out.path for out in item.outputs if out.path not in leaving and exists(out.path)]
        if there:
            made.update(dict.fromkeys(there))
        else:
            gone += 1
    if not matches:
        return None
    reliability: Reliability = "probabile" if "probabile" in matches else "certo"
    return SourceUse(file.path, tuple(made), gone, reliability)


def uses_of(
    entries: Iterable[HistoryEntry],
    files: Sequence[KnownFile],
    exists: Callable[[Path], bool] = _is_file,
) -> tuple[SourceUse, ...]:
    """The uses, in the order of `files`, of those that served as a source of a finished
    operation of `entries` (oldest first, as in the journal)."""
    finished = tuple(item for item in reversed(tuple(entries)) if item.outcome == "finished")
    leaving = frozenset(file.path for file in files)
    looked = cache(exists)  # each made file is looked at once (a network disk may be slow)
    uses = (_use_of(file, finished, leaving, looked) for file in files)
    return tuple(use for use in uses if use is not None)
