"""`import_labels`: the types of a labels file (the CSV of the block map) for the trainings.

The labels file has one row per folder: `path,type,note` (`core.blockmap.labels`). Each training
whose shown file lies under a row's folder (the closest one) gets that row's type when the user
has not chosen a type yet, and the row's note when the user has written no note. Types the user
chose are kept (`kept`), so the import can be repeated. A training that gets data for the first
time is anchored by the SHA-256 of its shown file (`library.edit`), so the import of many
trainings reads their files: `progress(done, total)` follows them, and `cancel()` stops the
import between two trainings (the types given so far stay in the index returned).
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.blockmap.labels import LoraLabels, label_for, label_usage
from anima_merger.core.jobs import CancelFn, ProgressFn
from anima_merger.library.edit import KEEP, DataChange, set_run_data
from anima_merger.library.model import LibraryIndex
from anima_merger.library.moves import HashFn
from anima_merger.library.runs import runs_of


@dataclass(frozen=True)
class LabelsImport:
    typed: int  # trainings that got a type
    kept: int  # trainings under a row whose type the user had chosen already
    unused_rows: tuple[Path, ...]  # folders of rows that matched no training
    cancelled: bool = False  # stopped by `cancel`: `typed` trainings got their type


def import_labels(
    index: LibraryIndex,
    labels: LoraLabels,
    hash_file: HashFn,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> tuple[LibraryIndex, LabelsImport]:
    """The index with the types of `labels` given to the trainings without one."""
    runs = runs_of(index)
    targets = []
    kept = 0
    for run in runs:
        row = label_for(labels, run.shown.path)
        if row is None:
            continue
        if run.data.type is not None:
            kept += 1
            continue
        targets.append((run, row))
    typed = 0
    for run, row in targets:
        if cancel is not None and cancel():
            break
        note = row.note if row.note and not run.data.note else KEEP
        change = DataChange(type=row.type, note=note)
        index = set_run_data(index, run.shown.path, change, hash_file)
        typed += 1
        if progress is not None:
            progress(typed, len(targets))
    usage = label_usage(labels, [run.shown.path for run in runs])
    report = LabelsImport(
        typed=typed, kept=kept, unused_rows=usage.unused_rows, cancelled=typed < len(targets)
    )
    return index, report
