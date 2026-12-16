"""The user's data follow a file that moved: `reattach` and `reanchor`.

Every record of the user's data keeps an anchor: the name, the size and the SHA-256 of one file
(for a training, the epoch shown when the data were written). When a record has no file any
more (the folder was moved or renamed, the file renamed), `reattach` hashes only the files of the
anchor's size that carry no data yet, and gives the record to the file with the same SHA-256:
a training takes the folder and the name of the file's training, a file record takes the file's
path. The SHA-256 makes the match certain; only files of the same size are read (with
`progress`), and a file that cannot be read is skipped. `reanchor` gives a new anchor to a record
whose anchor file was deleted, or changed (another size or another modification time) while its
training or file is still there, so that a later move still finds it. The chosen epoch follows
files renamed together (`acl-000001` to `hero-000001`); one whose file is not in the found
training is kept: it is chosen again when its file comes back.
"""

from collections.abc import Callable
from pathlib import Path

from anima_merger.core.compat_epochs_meta import split_epoch_suffix
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.library.model import Anchor, FileFacts, FileRecord, LibraryIndex, RunRecord
from anima_merger.library.runs import Run, pending_files, pending_runs, run_key, runs_of

HashFn = Callable[[Path], str]


class _Hashes:
    """SHA-256 of the files of the index, computed at most once and kept in their facts."""

    def __init__(
        self,
        index: LibraryIndex,
        hash_file: HashFn,
        cancel: CancelFn | None,
        progress: ProgressFn | None = None,
        total: int = 0,
    ) -> None:
        self.files = {item.path: item for item in index.files}
        self._hash_file = hash_file
        self._cancel = cancel
        self._progress = progress
        self._total = total
        self._done = 0
        self.stopped = False

    def of(self, facts: FileFacts) -> str | None:
        current = self.files[facts.path]
        if current.sha256 is not None:
            return current.sha256
        if self._cancel is not None and self._cancel():
            self.stopped = True
            return None
        try:
            digest = self._hash_file(facts.path)
        except (AnimaMergerError, OSError):
            return None
        finally:
            self._step()
        self.files[facts.path] = current.model_copy(update={"sha256": digest})
        return digest

    def _step(self) -> None:
        self._done += 1
        if self._progress is not None:
            self._progress(self._done, max(self._total, self._done))

    def facts(self) -> tuple[FileFacts, ...]:
        return tuple(self.files.values())


def _find(anchor: Anchor, candidates: list[FileFacts], hashes: _Hashes) -> FileFacts | None:
    for facts in candidates:
        if facts.size == anchor.size and hashes.of(facts) == anchor.sha256:
            return facts
        if hashes.stopped:
            return None
    return None


def _anchor_of(facts: FileFacts, sha256: str) -> Anchor:
    return Anchor(name=facts.name, size=facts.size, sha256=sha256, mtime_ns=facts.mtime_ns)


def _names(run: Run) -> set[str]:
    return {facts.name for facts in run.files}


def _moved_choice(record: RunRecord, found: FileFacts, names: set[str]) -> str | None:
    """The name of the chosen epoch among `names`, the files of the training of `found`, the
    anchor file under its new name: a training renamed as a whole keeps its choice (`a-000001`
    after `a` became `b` is `b-000001`). Kept as it was when there is no such file: it is chosen
    again when its file comes back."""
    if record.chosen == record.anchor.name:
        return found.name
    if record.chosen is None or record.chosen in names:
        return record.chosen
    old_stem, _ = split_epoch_suffix(record.anchor.name)
    new_stem, _ = split_epoch_suffix(found.name)
    if not record.chosen.startswith(old_stem):
        return record.chosen
    renamed = new_stem + record.chosen.removeprefix(old_stem)
    return renamed if renamed in names else record.chosen


def _moved_cover(record: RunRecord, folder: Path) -> Path | None:
    """The cover of `record` after its training moved to `folder`: a picture inside the old
    folder (beside the files, in its sample folder) moved with it; one elsewhere stays."""
    cover = record.cover
    if cover is None or not cover.is_relative_to(record.folder):
        return cover
    return folder / cover.relative_to(record.folder)


def _moved_run(record: RunRecord, found: FileFacts, names: set[str]) -> RunRecord:
    folder, name = run_key(found)
    chosen = _moved_choice(record, found, names)
    anchor = _anchor_of(found, record.anchor.sha256)
    cover = _moved_cover(record, folder)
    return record.model_copy(
        update={"folder": folder, "name": name, "chosen": chosen, "anchor": anchor, "cover": cover}
    )


def _reattach_runs(index: LibraryIndex, hashes: _Hashes) -> tuple[tuple[RunRecord, ...], int]:
    taken = {(record.folder, record.name) for record in index.runs}
    candidates = [facts for facts in index.files if run_key(facts) not in taken]
    runs = {(run.folder, run.name): run for run in runs_of(index)}
    pending = set(pending_runs(index))
    records: list[RunRecord] = []
    moved = 0
    for record in index.runs:
        found = _find(record.anchor, candidates, hashes) if record in pending else None
        if found is None or run_key(found) in taken:
            records.append(record)
            continue
        taken.add(run_key(found))
        records.append(_moved_run(record, found, _names(runs[run_key(found)])))
        moved += 1
    return tuple(records), moved


def _reattach_files(index: LibraryIndex, hashes: _Hashes) -> tuple[tuple[FileRecord, ...], int]:
    taken = {record.path for record in index.file_data}
    candidates = [facts for facts in index.files if facts.path not in taken]
    pending = set(pending_files(index))
    records: list[FileRecord] = []
    moved = 0
    for record in index.file_data:
        found = _find(record.anchor, candidates, hashes) if record in pending else None
        if found is None or found.path in taken:
            records.append(record)
            continue
        taken.add(found.path)
        anchor = _anchor_of(found, record.anchor.sha256)
        records.append(record.model_copy(update={"path": found.path, "anchor": anchor}))
        moved += 1
    return tuple(records), moved


def _to_hash(index: LibraryIndex) -> int:
    """How many files a reattach may have to hash: those of a pending anchor's size."""
    anchors = [r.anchor for r in pending_runs(index)] + [r.anchor for r in pending_files(index)]
    sizes = {anchor.size for anchor in anchors}
    return sum(1 for f in index.files if f.sha256 is None and f.size in sizes)


def reattach(
    index: LibraryIndex,
    hash_file: HashFn,
    *,
    cancel: CancelFn | None = None,
    progress: ProgressFn | None = None,
) -> tuple[LibraryIndex, int]:
    """The index with the pending records given to their moved files, and how many moved."""
    if not pending_runs(index) and not pending_files(index):
        return index, 0
    hashes = _Hashes(index, hash_file, cancel, progress, _to_hash(index))
    runs, moved_runs = _reattach_runs(index, hashes)
    file_data, moved_files = _reattach_files(index, hashes)
    updated = index.model_copy(
        update={"files": hashes.facts(), "runs": runs, "file_data": file_data}
    )
    return updated, moved_runs + moved_files


def _same_file(facts: FileFacts | None, anchor: Anchor) -> bool:
    """Whether `facts` is still the file `anchor` was taken from (as far as size and date say)."""
    if facts is None or facts.size != anchor.size:
        return False
    return anchor.mtime_ns is None or facts.mtime_ns == anchor.mtime_ns


def _new_anchor(record_anchor: Anchor, facts: FileFacts, hashes: _Hashes) -> Anchor:
    digest = hashes.of(facts)
    return record_anchor if digest is None else _anchor_of(facts, digest)


def _renamed_anchor(record: RunRecord, run: Run, hashes: _Hashes) -> FileFacts | None:
    """The anchor file of `record` under a new name in its own training (the name written in the
    files groups them still). Looked for only when the chosen epoch is gone too: the files of a
    training usually have the same size, so all of them may be read."""
    if record.chosen is None or record.chosen in _names(run):
        return None
    return _find(record.anchor, list(run.files), hashes)


def _reanchored_runs(index: LibraryIndex, hashes: _Hashes) -> tuple[RunRecord, ...]:
    by_key = {(run.folder, run.name): run for run in runs_of(index)}
    records: list[RunRecord] = []
    for record in index.runs:
        run = by_key.get((record.folder, record.name))
        anchored = (
            None
            if run is None
            else next((f for f in run.files if f.name == record.anchor.name), None)
        )
        if run is None or _same_file(anchored, record.anchor):
            records.append(record)
            continue
        renamed = _renamed_anchor(record, run, hashes) if anchored is None else None
        if renamed is not None:
            records.append(_moved_run(record, renamed, _names(run)))
            continue
        if hashes.stopped:  # not looked for to the end: the next scan does
            records.append(record)
            continue
        anchor = _new_anchor(record.anchor, run.shown, hashes)
        records.append(record.model_copy(update={"anchor": anchor}))
    return tuple(records)


def _reanchored_files(index: LibraryIndex, hashes: _Hashes) -> tuple[FileRecord, ...]:
    by_path = {item.path: item for item in index.files}
    records: list[FileRecord] = []
    for record in index.file_data:
        facts = by_path.get(record.path)
        if facts is None or _same_file(facts, record.anchor):
            records.append(record)
            continue
        anchor = _new_anchor(record.anchor, facts, hashes)
        records.append(record.model_copy(update={"anchor": anchor}))
    return tuple(records)


def reanchor(
    index: LibraryIndex, hash_file: HashFn, *, cancel: CancelFn | None = None
) -> LibraryIndex:
    """The index with a new anchor for each record whose anchor file is gone or changed."""
    hashes = _Hashes(index, hash_file, cancel)
    runs = _reanchored_runs(index, hashes)
    file_data = _reanchored_files(index, hashes)
    return index.model_copy(update={"files": hashes.facts(), "runs": runs, "file_data": file_data})
