"""Identical copies of a LoRA in more than one folder of the Library.

The same file is often kept twice, for example in the user's LoRA folder and in the folder of
another app (Krita). Two files are copies when they have the same size and the same SHA-256.
`hash_same_size` hashes, after a scan, only the files that look alike in another folder: same size
and the same facts read from the header (name of the training, epoch, steps, modules, rank, alpha,
blocks). The epochs of one training share their size but not their epoch, so they are not hashed; a
scan of hundreds of files hashes only the likely copies. `find_copies` then tells which trainings
are made only of copies of files listed in a training that comes first (in a folder earlier in the
Library's list, else by path): the page lists those once, and the detail of each file names its
copies. No file is moved or deleted.
"""

import os
from collections import defaultdict
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.library.model import FileFacts, LibraryIndex
from anima_merger.library.moves import HashFn
from anima_merger.library.runs import Run, RunKey


def hash_same_size(
    index: LibraryIndex,
    hash_file: HashFn,
    *,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
) -> LibraryIndex:
    """`index` with the SHA-256 of every file that looks like a file in another folder.

    A file that cannot be read keeps no hash (it may be gone since the scan); a cancel keeps the
    hashes made so far."""
    looks = [(item, _look(item)) for item in index.files]
    folders: dict[Look, set[Path]] = defaultdict(set)
    for item, look in looks:
        folders[look].add(item.path.parent)
    wanted = [item for item, look in looks if item.sha256 is None and len(folders[look]) > 1]
    if not wanted:
        return index
    hashed: dict[Path, str] = {}
    for done, item in enumerate(wanted, start=1):
        if cancel is not None and cancel():
            break
        with suppress(OSError):  # gone or unreadable since the scan: not a copy to tell
            hashed[item.path] = hash_file(item.path)
        if progress is not None:
            progress(done, len(wanted))
    if not hashed:
        return index
    files = tuple(
        item.model_copy(update={"sha256": hashed[item.path]}) if item.path in hashed else item
        for item in index.files
    )
    return index.model_copy(update={"files": files})


Look = tuple[
    int,
    str,
    int | None,
    int | None,
    int | None,
    int | None,
    int | None,
    float | None,
    float | None,
    int | None,
]


def _look(item: FileFacts) -> Look:
    """What two copies of a file share without reading it again."""
    return (
        item.size,
        item.run_name,
        item.epoch,
        item.steps,
        item.modules,
        item.rank_min,
        item.rank_max,
        item.alpha_min,
        item.alpha_max,
        item.blocks,
    )


@dataclass(frozen=True)
class Copies:
    """`hidden`: the trainings listed elsewhere; `of`: each copied file and its other copies."""

    hidden: frozenset[RunKey] = frozenset()
    of: tuple[tuple[Path, tuple[Path, ...]], ...] = ()  # copies in other folders only

    def others(self, path: Path) -> tuple[Path, ...]:
        return next((copies for item, copies in self.of if item == path), ())


def _rank(run: Run, folders: Sequence[Path]) -> tuple[int, str]:
    """Trainings in a folder earlier in the Library's list come first, then by path; inside
    nested Library folders the deepest one that holds the training counts."""
    holding = [
        (len(folder.parts), place)
        for place, folder in enumerate(Path(os.path.abspath(f)) for f in folders)
        if run.folder == folder or folder in run.folder.parents
    ]
    place = max(holding)[1] if holding else len(folders)
    return place, str(run.folder)


def _groups(files: Sequence[FileFacts]) -> dict[tuple[int, str], list[FileFacts]]:
    groups: dict[tuple[int, str], list[FileFacts]] = defaultdict(list)
    for item in files:
        if item.sha256 is not None:
            groups[(item.size, item.sha256)].append(item)
    return {key: items for key, items in groups.items() if len(items) > 1}


def _has_user_data(run: Run, with_records: frozenset[Path]) -> bool:
    return run.record is not None or any(item.path in with_records for item in run.files)


def find_copies(
    runs: Sequence[Run], folders: Sequence[Path], with_records: frozenset[Path] = frozenset()
) -> Copies:
    """Which trainings are only copies of others listed first, and the copies of each file in
    other folders. A training with the user's data (its record, or a record of one of its files,
    `with_records`) stays listed, so that those data can still be seen and changed."""
    files = [item for run in runs for item in run.files]
    groups = _groups(files)
    if not groups:
        return Copies()
    rank = {(run.folder, run.name): _rank(run, folders) for run in runs}
    run_of = {item.path: (run.folder, run.name) for run in runs for item in run.files}
    first: dict[tuple[int, str], tuple[int, str]] = {
        key: min(rank[run_of[item.path]] for item in items) for key, items in groups.items()
    }
    of = tuple(
        (item.path, others)
        for items in groups.values()
        for item in items
        if (others := tuple(o.path for o in items if o.path.parent != item.path.parent))
    )
    hidden = set()
    for run in runs:
        key = (run.folder, run.name)
        copied = [groups.get((item.size, item.sha256 or "")) for item in run.files]
        if _has_user_data(run, with_records):
            continue
        if all(copied) and all(
            first[(item.size, item.sha256 or "")] < rank[key] for item in run.files
        ):
            hidden.add(key)
    return Copies(frozenset(hidden), of)


def listed_runs(runs: Sequence[Run], copies: Copies) -> tuple[Run, ...]:
    """The trainings the page lists: those made only of copies are left out."""
    return tuple(run for run in runs if (run.folder, run.name) not in copies.hidden)
