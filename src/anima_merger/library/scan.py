"""`scan_library`: look through the Library folders and bring the index up to date.

Each LoRA file found (`library.walk`) keeps its facts when its size, its modification time and
the reader version are the same as in the index (with the SHA-256 already known); otherwise its
header is read again (`library.facts`). Files no longer found leave the index, but the user's
data never do: they wait, pending, until their file is found again (`library.moves`, by SHA-256)
or the user forgets them. `progress(done, total)` follows the files; `cancel()` is asked before
each file and each hash. A file whose name has control or invisible characters cannot be kept
in the index: it is skipped and named (`skipped`). A scan that ends without a cancel remembers
its folders and its time (`scanned_folders`, `scanned_at_ns`): the Library page says when the
folders changed since. A cancelled scan returns what it read so far, and the files it did not
reach keep their old facts, so that saving it loses nothing. The first scan of many files takes
a while (the small alpha tensors are read from all over each file); later scans read only what
changed.
"""

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.library.facts import read_file_facts
from anima_merger.library.model import READER_VERSION, FileFacts, LibraryIndex
from anima_merger.library.moves import HashFn, reanchor, reattach
from anima_merger.library.walk import find_lora_files

ReadFn = Callable[[Path], FileFacts]


@dataclass(frozen=True)
class ScanOutcome:
    """The updated index and what the scan did."""

    index: LibraryIndex
    read: int  # headers read
    reused: int  # files unchanged since the last scan
    unreadable_files: int  # files that could not be read as a LoRA (kept with their problem)
    reattached: int  # records of the user's data that followed a moved file
    missing_folders: tuple[Path, ...]
    unreadable_folders: tuple[Path, ...]
    cancelled: bool
    skipped: tuple[Path, ...] = ()  # files whose name cannot be kept (control characters)
    pictures: int | None = None  # pictures of the LoRAs found after the files; None: not looked
    pictures_stopped: bool = False  # the search of pictures was stopped: the old ones are kept


def _unchanged(old: FileFacts | None, path: Path) -> FileFacts | None:
    if old is None or old.reader != READER_VERSION:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return None
    return old if (stat.st_size, stat.st_mtime_ns) == (old.size, old.mtime_ns) else None


def _hash(path: Path) -> str:
    return sha256_of_file(path)


def scan_library(
    index: LibraryIndex,
    folders: Sequence[Path],
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
    read_facts: ReadFn = read_file_facts,
    hash_file: HashFn = _hash,
    hash_progress: ProgressFn | None = None,
    now_ns: Callable[[], int] = time.time_ns,
) -> ScanOutcome:
    """The index brought up to date with the files under `folders` (see the module text)."""
    found = find_lora_files(folders)
    old = {item.path: item for item in index.files}
    kept: list[FileFacts] = []
    skipped: list[Path] = []
    read = reused = 0
    cancelled = False
    total = len(found.files)
    for done, path in enumerate(found.files, start=1):
        if cancel is not None and cancel():
            cancelled = True
            kept.extend(old[rest] for rest in found.files[done - 1 :] if rest in old)
            break
        same = _unchanged(old.get(path), path)
        if same is not None:
            kept.append(same)
            reused += 1
        else:
            try:
                kept.append(read_facts(path))
                read += 1
            except OSError:
                pass  # the file went away between the listing and the reading
            except ValidationError:
                skipped.append(path)  # a name with control or invisible characters
        if progress is not None:
            progress(done, total)
    updated = index.model_copy(update={"files": tuple(kept)})
    reattached = 0
    if not cancelled:
        updated, reattached = reattach(updated, hash_file, cancel=cancel, progress=hash_progress)
        updated = reanchor(updated, hash_file, cancel=cancel)
        cancelled = cancel is not None and cancel()
    if not cancelled:
        scanned = tuple(Path(os.path.abspath(folder)) for folder in folders)
        updated = updated.model_copy(update={"scanned_folders": scanned, "scanned_at_ns": now_ns()})
    return ScanOutcome(
        index=updated,
        read=read,
        reused=reused,
        unreadable_files=sum(1 for item in kept if item.problem is not None),
        reattached=reattached,
        missing_folders=found.missing_folders,
        unreadable_folders=found.unreadable_folders,
        cancelled=cancelled,
        skipped=tuple(skipped),
    )


def _with_hashes(
    files: tuple[FileFacts, ...], known: tuple[FileFacts, ...]
) -> tuple[FileFacts, ...]:
    """`files` with the hashes of `known`, for the files that are the same in both."""
    hashes = {(item.path, item.size, item.mtime_ns): item.sha256 for item in known}
    return tuple(
        item.model_copy(update={"sha256": hashes.get((item.path, item.size, item.mtime_ns))})
        if item.sha256 is None
        else item
        for item in files
    )


def rebase_scan(
    start: LibraryIndex,
    scanned: LibraryIndex,
    current: LibraryIndex,
    *,
    hash_file: HashFn = _hash,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
) -> LibraryIndex:
    """The scan result `scanned` (made from `start`) laid over `current`, the index as it is now.

    When something changed while the scan ran (another command, the window), the files and the
    pictures of the scan are kept with the answers of Civitai and the hashes of `current`. When
    the user's data changed too, those of `current` are kept, and they are given to moved files
    again. Otherwise `scanned` is the answer as it is.
    """
    if current == start:
        return scanned
    files = _with_hashes(scanned.files, current.files)
    if (current.runs, current.file_data) == (start.runs, start.file_data):
        return scanned.model_copy(update={"files": files, "civitai": current.civitai})
    laid = {
        "files": files,
        "pictures": scanned.pictures,
        "scanned_folders": scanned.scanned_folders,
        "scanned_at_ns": scanned.scanned_at_ns,
    }
    merged, _ = reattach(
        current.model_copy(update=laid),
        hash_file,
        cancel=cancel,
        progress=progress,
    )
    return reanchor(merged, hash_file, cancel=cancel)
