"""`read_civitai_infos`: the `.civitai.info` files other programs leave beside a LoRA.

Programs that download from Civitai (Civitai Helper for A1111 and Forge, and others) save beside
`name.safetensors` a `name.civitai.info`: the answer of civitai.com about that file, the same as
the by-hash answer this app asks for (`library.civitai_parse`). It is read after a scan, without
any network: the LoRA is hashed once (the hash is kept, only when the file did not change since
the scan), and the answer is kept only when its files name that SHA-256: one about another file,
or without a SHA-256 to compare, is refused. The content is untrusted: read from a regular file
only (a pipe or a device never blocks), up to `MAX_INFO_BYTES`, through the same checks as an
answer of the site. The info file has no creator and no tags: `model_checked` False lets the next
search of Civitai add them.

A search of this app that found the file wins: the info file is not read for it (a "not found"
gives way to the info file). An info file not changed since it was read (same time) is not read
again; copies of the same LoRA share one answer. The answer of an info file that is gone (or whose
LoRA left the Library) leaves the index. A stop keeps what was done so far.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

from anima_merger.core.hashing import HashError, sha256_of_file
from anima_merger.core.io import SafetensorsHeaderError, open_regular
from anima_merger.core.jobs import CancelFn, Cancelled, ProgressFn
from anima_merger.library.civitai_client import MAX_ANSWER_BYTES
from anima_merger.library.civitai_parse import CivitaiAnswerError, facts_from_version
from anima_merger.library.model import MAX_CIVITAI, CivitaiFacts, FileFacts, LibraryIndex

INFO_SUFFIX: Final = ".civitai.info"
MAX_INFO_BYTES: Final = MAX_ANSWER_BYTES
INFO_SITE: Final = "com"  # the programs that write these files ask civitai.com


class InfoHashFn(Protocol):
    """`core.hashing.sha256_of_file`, or a stand-in for tests."""

    def __call__(
        self,
        path: Path,
        *,
        expected_size: int | None = None,
        progress: ProgressFn | None = None,
        cancel: CancelFn | None = None,
    ) -> str: ...


@dataclass(frozen=True)
class InfoOutcome:
    """The index with the answers of the info files, and what was done."""

    index: LibraryIndex
    read: int  # info files read now
    refused: tuple[Path, ...]  # info files that could not be used (named to the user)
    cancelled: bool


class _UnusableError(Exception):
    """An info file that cannot be used (too large, not JSON, about another file)."""


def info_path(lora: Path) -> Path:
    """`name.civitai.info` beside `name.safetensors` (the suffix in any case)."""
    return lora.with_name(os.path.splitext(lora.name)[0] + INFO_SUFFIX)


def _read_json(path: Path) -> object:
    try:
        handle, _ = open_regular(path)
    except SafetensorsHeaderError as exc:  # a folder, a pipe, a device, an odd name
        raise _UnusableError(path) from exc
    with handle:
        data = handle.read(MAX_INFO_BYTES + 1)
    if len(data) > MAX_INFO_BYTES:
        raise _UnusableError(path)
    try:
        return json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError) as exc:  # not JSON, not UTF-8, nested too deep
        raise _UnusableError(path) from exc


def _answer(path: Path, sha256: str, mtime_ns: int) -> CivitaiFacts:
    try:
        facts = facts_from_version(_read_json(path), sha256, INFO_SITE, mtime_ns)
    except CivitaiAnswerError as exc:
        raise _UnusableError(path) from exc
    if not facts.verified:  # no SHA-256 to compare: it may be about another file
        raise _UnusableError(path)
    return facts.model_copy(update={"source": "file", "model_checked": False})


@dataclass
class _Reading:
    """The work of one call, built up file by file (local to `read_civitai_infos`)."""

    answers: dict[tuple[str, str], CivitaiFacts]
    hashes: dict[Path, str] = field(default_factory=dict)
    present: set[str] = field(default_factory=set)  # SHA-256 of LoRAs with an info file now
    done: set[str] = field(default_factory=set)  # SHA-256 whose answer this call settled
    unsure: bool = False  # an info file whose LoRA gave no SHA-256: answers are not dropped
    read: int = 0
    refused: tuple[Path, ...] = ()

    def refuse(self, path: Path) -> None:
        self.refused = (*self.refused, path)

    def lay(self, answer: CivitaiFacts) -> None:
        key = (answer.sha256, answer.site)
        self.answers.pop(key, None)  # the newest last: the oldest are dropped past the limit
        self.answers[key] = answer
        self.read += 1


def _info_mtime(item: FileFacts) -> int | None:
    try:
        return os.stat(info_path(item.path)).st_mtime_ns
    except OSError:
        return None


def _unchanged(item: FileFacts) -> bool:
    try:
        stat = os.stat(item.path)
    except OSError:
        return False
    return (stat.st_size, stat.st_mtime_ns) == (item.size, item.mtime_ns)


def _sha256(
    reading: _Reading,
    item: FileFacts,
    hash_file: InfoHashFn,
    cancel: CancelFn | None,
    progress: ProgressFn | None,
) -> str | None:
    """The SHA-256 of the LoRA of `item`, hashed when not known; None when it cannot be used
    (refused), or when it changed since the scan (the next scan sees it). Cancelled goes up."""
    if item.sha256 is not None:
        return item.sha256
    try:
        sha256 = hash_file(item.path, expected_size=item.size, progress=progress, cancel=cancel)
    except (OSError, HashError, SafetensorsHeaderError):  # SafetensorsHeaderError: FileChanged
        reading.refuse(info_path(item.path))
        return None
    if not _unchanged(item):
        return None
    reading.hashes[item.path] = sha256
    return sha256


def _one(reading: _Reading, item: FileFacts, mtime_ns: int, sha256: str) -> None:
    reading.present.add(sha256)
    if sha256 in reading.done:
        return  # a copy of a LoRA settled already in this call: they share the answer
    old = reading.answers.get((sha256, INFO_SITE))
    if old is not None and old.source == "network" and old.found:
        reading.done.add(sha256)
        return  # a search of this app that found the file wins
    if old is not None and old.source == "file" and old.checked_at_ns == mtime_ns:
        reading.done.add(sha256)
        return  # not changed since it was read
    try:
        reading.lay(_answer(info_path(item.path), sha256, mtime_ns))
    except (_UnusableError, OSError):
        reading.refuse(info_path(item.path))  # another copy of the LoRA may still be read
        return
    reading.done.add(sha256)


def _keep_unread(reading: _Reading, item: FileFacts) -> None:
    """An info file beside a LoRA that is not read now: its answer stays."""
    if item.sha256 is None:
        reading.unsure = True
    else:
        reading.present.add(item.sha256)


def _outcome(index: LibraryIndex, reading: _Reading, *, cancelled: bool) -> InfoOutcome:
    answers = reading.answers
    if not cancelled and not reading.unsure:  # every file seen: answers of info files gone leave
        answers = {
            key: answer
            for key, answer in answers.items()
            if answer.source != "file" or answer.sha256 in reading.present
        }
    files = tuple(
        item.model_copy(update={"sha256": reading.hashes[item.path]})
        if item.path in reading.hashes
        else item
        for item in index.files
    )
    civitai = tuple(answers.values())[-MAX_CIVITAI:]
    updated = index.model_copy(update={"files": files, "civitai": civitai})
    return InfoOutcome(updated, reading.read, reading.refused, cancelled=cancelled)


def read_civitai_infos(
    index: LibraryIndex,
    *,
    hash_file: InfoHashFn = sha256_of_file,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
) -> InfoOutcome:
    """`index` with the answers of the `.civitai.info` files beside its LoRAs. `cancel()` is asked
    before each file and while one is hashed (`progress(bytes, total)` follows it); a stop keeps
    what was done."""
    reading = _Reading({(a.sha256, a.site): a for a in index.civitai})
    for item in index.files:
        mtime_ns = _info_mtime(item)
        if mtime_ns is None:
            continue
        if item.problem is not None:
            _keep_unread(reading, item)
            continue
        if cancel is not None and cancel():
            return _outcome(index, reading, cancelled=True)
        try:
            sha256 = _sha256(reading, item, hash_file, cancel, progress)
        except Cancelled:
            return _outcome(index, reading, cancelled=True)
        if sha256 is None:
            reading.unsure = True
        else:
            _one(reading, item, mtime_ns, sha256)
    return _outcome(index, reading, cancelled=False)
