"""Write the text encoder part of a LoRA as a file of its own, tensors copied byte for byte.

The plan (`core.lora_te_plan`) says which files; this module writes them. Each file holds only the
`lora_te_*` tensors of its LoRA (down, up and alpha), exactly as stored: the strength is not
applied, because it is chosen when the LoRA is loaded. The metadata is the one of the source
without the hashes sd-scripts wrote (`sshs_legacy_hash`, `sshs_model_hash`,
`modelspec.hash_sha256`: they describe the whole source file) and without any key of this app
(`anima_merger.*`: a remap stamp or a recipe says how the source was made, not this file), plus
the stamp `anima_merger.text_encoder_part` (the file it was extracted from and the app version).
Tensors are read one at a time, and the files are written through the atomic writer (`*.partial`,
renamed when complete, never overwritten).

All or nothing: when a file fails (or the job is cancelled) the files this call already published
are removed, but only those this call created: the identity (device, inode, size and time) of
each file is taken right after it is published, and a file that is no longer a regular file with
that identity is left in place (`remove_written` says so). What could not be removed, or was
left, is named in notes of the error.
"""

import os
import stat
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from anima_merger import __version__
from anima_merger.core.atomic_file import PublishedSyncError
from anima_merger.core.io import short_text
from anima_merger.core.io_tensor_data import open_tensors
from anima_merger.core.io_write import PlannedTensor, write_safetensors
from anima_merger.core.jobs import CancelFn
from anima_merger.core.lora_te_plan import STAMP_KEY, TePart
from anima_merger.core.precision import DATA_HASH_KEYS, LEGACY_HASH_KEY, without_hashes

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer

APP_KEY_PREFIX = "anima_merger."


@dataclass(frozen=True)
class WrittenFile:
    """A file this run published, with the identity it had right after: (device, inode, size,
    modification time in ns)."""

    path: Path
    identity: tuple[int, int, int, int]


@dataclass(frozen=True)
class Removal:
    """What `remove_written` did: removed, left in place (no longer the file this run made), and
    failed (the operating system refused to delete it)."""

    removed: tuple[Path, ...]
    left_in_place: tuple[Path, ...]
    failed: tuple[Path, ...]


def _identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def identity_of(path: Path) -> tuple[int, int, int, int]:
    """The (device, inode, size, modification time) of the file at `path`, links not followed.
    The size and the time tell a replacement from the file when the system reused its inode."""
    return _identity(os.lstat(path))


def te_metadata(part: TePart) -> dict[str, str]:
    """The metadata of the file of `part`: the source's without hashes and app keys, plus the
    stamp."""
    kept = without_hashes(part.header.metadata, (LEGACY_HASH_KEY, *DATA_HASH_KEYS))
    kept = {key: value for key, value in kept.items() if not key.startswith(APP_KEY_PREFIX)}
    stamp = (
        f"text encoder part extracted from {short_text(part.header.path.name)} by anima-merger "
        f"{__version__}"
    )
    return {**kept, STAMP_KEY: stamp}


def _tensors(part: TePart) -> Iterator[tuple[str, "ReadableBuffer"]]:
    with open_tensors(part.header) as reader:
        for key in part.keys:
            yield key, reader.read_raw(key)


def _write_one(part: TePart, protected: Iterable[Path], cancel: CancelFn | None) -> Path:
    infos = [part.header.tensors[key] for key in part.keys]
    planned = [PlannedTensor(info.name, info.dtype, info.shape) for info in infos]
    return write_safetensors(
        part.dest,
        planned,
        _tensors(part),
        metadata=te_metadata(part),
        protected=[*protected, part.header.path],
        cancel=cancel,
    )


def _still_ours(file: WrittenFile) -> bool | None:
    """True: the file is the one this run made. False: something else is there. None: gone."""
    try:
        info = os.lstat(file.path)
    except FileNotFoundError:
        return None
    return stat.S_ISREG(info.st_mode) and _identity(info) == file.identity


def remove_written(files: Iterable[WrittenFile]) -> Removal:
    """Delete the files this run made; one that was replaced by something else is left alone.

    A file that is already gone counts as removed.
    """
    removed: list[Path] = []
    left: list[Path] = []
    failed: list[Path] = []
    for file in files:
        ours = _still_ours(file)
        if ours is None:
            continue
        if not ours:
            left.append(file.path)
            continue
        try:
            file.path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            failed.append(file.path)
        else:
            removed.append(file.path)
    return Removal(tuple(removed), tuple(left), tuple(failed))


def _rollback(written: Sequence[WrittenFile], failure: BaseException) -> None:
    report = remove_written(written)
    for path in report.failed:
        failure.add_note(f"could not remove {str(path)!r}: delete it by hand")
    for path in report.left_in_place:
        failure.add_note(f"left in place {str(path)!r}: it is not the file this run wrote")


def write_te_parts(
    parts: Sequence[TePart], *, protected: Iterable[Path], cancel: CancelFn | None = None
) -> tuple[WrittenFile, ...]:
    """Write the file of every part and return what was written, in order; all or nothing.

    The errors are those of `write_safetensors` and of the reader (SafeWriteError for a
    destination that appeared since the plan, Cancelled when `cancel()` says so). On any failure
    the files already published by this call are removed before the error goes on; that includes
    a file that was published and whose folder could not be synced afterwards.
    """
    guard = list(protected)
    written: list[WrittenFile] = []
    try:
        for part in parts:
            try:
                path = _write_one(part, guard, cancel)
            except PublishedSyncError:
                written.append(WrittenFile(part.dest, identity_of(part.dest)))
                raise
            written.append(WrittenFile(path, identity_of(path)))
    except BaseException as failure:
        _rollback(written, failure)
        raise
    return tuple(written)
