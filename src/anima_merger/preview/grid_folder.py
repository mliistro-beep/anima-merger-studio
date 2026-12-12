"""The folder of a grid and its `grid.json`.

`grid.json` holds the definition (the base request by file name, never a folder, and the axes
with their values), the files of the models (the resolved path, the size and the time of each,
which decide that a resumed grid is made with the same files) and the list of the cells with their
file names and values. It is written by
the app before the script starts, as a new file (written as `grid.json.partial`, then given its
name without replacing anything), so a folder that holds a different definition is never changed.

Running the same command on a folder with the same definition resumes it: the cells whose PNG is
there are skipped. A grid begun with another noise (`noise_version`) is not resumed, unless all its
images are there: the new images would not be comparable with them. A different definition, a
folder with other files and no `grid.json`, or an unfinished image of an earlier run
(`NAME.png.partial`, which this run did not create and so never removes) is refused with a message
that says what to do.
"""

import errno
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message
from anima_merger.preview.grid_axes import Axis
from anima_merger.preview.grid_cells import Cell
from anima_merger.preview.grid_lock import GRID_LOCK
from anima_merger.preview.merge_job import MergeJobError, read_job_bytes
from anima_merger.preview.noise_version import NOISE_VERSION
from anima_merger.preview.request import GenerationRequest, LoraUse
from anima_merger.preview.script_run import partial_path

GRID_FILE = "grid.json"
_GENERATOR = "Anima Merger Studio"
_FILE_MODE = 0o644
_FIRST_NOISE = 1  # of the folders made before the noise was written
MAX_GRID_FILE_BYTES = 1024 * 1024  # a grid.json of 100 cells is a few tens of KiB
_NO_HARD_LINKS = (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP)
_UNCHANGED = "Use another folder with --out, or put back the same file"


class GridFolderError(AnimaMergerError):
    """The folder of the grid cannot be used; the message says what to do."""


@dataclass(frozen=True)
class FolderState:
    exists: bool
    has_definition: bool
    done: tuple[int, ...]  # the numbers of the cells whose image is there


def _lora_entry(lora: LoraUse) -> dict[str, object]:
    entry: dict[str, object] = {"file": lora.path.name, "strength": lora.strength}
    if lora.block_scale is not None:  # left out when there is none: older folders stay the same
        entry["block_scale"] = lora.block_scale.model_dump(mode="json")
    return entry


def _base(request: GenerationRequest) -> dict[str, object]:
    values = request.model_dump(mode="json", exclude={"checkpoint", "loras", "merge"})
    merge = request.merge
    return {
        "checkpoint": request.checkpoint.name,
        "loras": [_lora_entry(lora) for lora in request.loras],
        **values,
        **(
            {}
            if merge is None
            else {
                "merge": {
                    **merge.model_dump(mode="json", exclude={"sources"}),
                    "sources": [path.name for path in merge.sources],
                }
            }
        ),
    }


def _file_entry(role: str, path: Path) -> dict[str, object]:
    """The identity of a model file: its resolved path, size and time (None when it is not
    there; the plan has refused the grid before that matters)."""
    resolved = Path(os.path.abspath(path)).resolve()
    try:
        info = os.stat(resolved)
    except OSError:
        return {"role": role, "path": str(resolved), "size": None, "mtime_ns": None}
    return {"role": role, "path": str(resolved), "size": info.st_size, "mtime_ns": info.st_mtime_ns}


def _model_files(request: GenerationRequest, axes: Sequence[Axis]) -> list[dict[str, object]]:
    """Every model file of the grid by role: the checkpoint, the LoRAs, the sources of the merge
    and the values of a model axis (a relative one is taken from the folder of the command)."""
    entries = [_file_entry("checkpoint", request.checkpoint)]
    entries += [_file_entry(f"lora {n}", lora.path) for n, lora in enumerate(request.loras, 1)]
    if request.merge is not None:
        entries += [
            _file_entry(f"merge source {n}", path)
            for n, path in enumerate(request.merge.sources, 1)
        ]
    for axis in axes:
        if axis.name == "model":
            entries += [
                _file_entry(f"model axis value {n}", Path(value))
                for n, value in enumerate(axis.values, 1)
            ]
    return entries


def grid_description(
    request: GenerationRequest,
    axes: Sequence[Axis],
    cells: Sequence[Cell],
    version: str,
    scale_lora: int | None = None,
    explore_seed: int | None = None,
) -> dict[str, object]:
    """What `grid.json` holds. `definition` and `files` decide whether a folder is the same
    grid made with the same files. `scale_lora` (from 1) is the LoRA the scale axis scales and
    `explore_seed` the seed of an `explore` run: each is part of the definition only when it is
    given, so older folders keep theirs."""
    scaled: dict[str, object] = (
        {}
        if scale_lora is None
        else {
            "scale_lora": {
                "number": scale_lora,
                "file": request.loras[scale_lora - 1].path.name,
            }
        }
    )
    return {
        "generator": _GENERATOR,
        "version": version,
        "noise": NOISE_VERSION,
        "files": _model_files(request, axes),
        "definition": {
            "base": _base(request),
            "axes": [
                {"flag": axis.flag, "name": axis.name, "values": list(axis.values)} for axis in axes
            ],
            **scaled,
            **({} if explore_seed is None else {"explore": {"seed": explore_seed}}),
        },
        "cells": [
            {"number": cell.number, "file": cell.file_name, "values": dict(cell.values)}
            for cell in cells
        ],
    }


def _different(folder: Path) -> GridFolderError:
    return GridFolderError(
        message(
            folder,
            f"this folder holds a different grid ({GRID_FILE} has another definition), and "
            "nothing in it was changed",
            "Choose another folder with --out, or give the same values to resume that grid",
        )
    )


def _damaged(path: Path) -> GridFolderError:
    return GridFolderError(
        message(
            path,
            "the file of the grid cannot be read (it is damaged, not a plain file or too large)",
            "Choose another folder with --out, or delete this one if it is not needed",
        )
    )


def _stored(folder: Path) -> object:
    """What `grid.json` holds; GridFolderError when it is not a plain, small, valid JSON file."""
    path = folder / GRID_FILE
    try:
        data = read_job_bytes(path, MAX_GRID_FILE_BYTES, "the grid file")
        if len(data) > MAX_GRID_FILE_BYTES:
            raise _damaged(path)
        return json.loads(data)
    except (MergeJobError, ValueError, RecursionError) as error:
        raise _damaged(path) from error


def _why_changed(old: dict[str, Any], current: dict[str, object]) -> str:
    if old.get("path") != current["path"]:
        return f"its path is not the same (the grid was made with {old.get('path')!r})"
    if old.get("size") != current["size"]:
        return f"its size is not the same (it was {old.get('size')} bytes)"
    return "it was modified since the grid was made (its time is not the same)"


def _check_files(folder: Path, stored: object, current: list[dict[str, object]]) -> None:
    """GridFolderError naming the first model file that is not the one the grid was made with."""
    if not isinstance(stored, list):
        raise _different(folder)
    by_role = {e.get("role"): e for e in stored if isinstance(e, dict)}
    for entry in current:
        old = by_role.get(entry["role"])
        if old is None:
            raise _different(folder)
        if old != entry:
            raise GridFolderError(
                message(
                    Path(str(entry["path"])),
                    f"this file ({entry['role']}) is not the one the grid in {str(folder)!r} was "
                    f"made with: {_why_changed(old, entry)}",
                    _UNCHANGED,
                )
            )


def _check_noise(folder: Path, stored: dict[str, Any], description: dict[str, object]) -> None:
    """GridFolderError when images with another noise would be added to those of the folder."""
    cells: Any = description["cells"]
    whole = all(os.path.lexists(folder / cell["file"]) for cell in cells)
    if whole or stored.get("noise", _FIRST_NOISE) == description["noise"]:
        return
    raise GridFolderError(
        message(
            folder,
            "this grid was begun with another version of the app, which drew another noise for "
            "the same seed: the images still to make would not be comparable with it, and "
            "nothing in it was changed",
            "Make the whole grid again in another folder with --out",
        )
    )


def _check_same_grid(folder: Path, description: dict[str, object]) -> None:
    stored = _stored(folder)
    if not isinstance(stored, dict) or stored.get("definition") != description["definition"]:
        raise _different(folder)
    _check_noise(folder, stored, description)
    current: Any = description["files"]
    _check_files(folder, stored.get("files"), current)


def _check_folder(folder: Path) -> bool:
    """True when it is there as a folder, False when it is not there; GridFolderError when
    something that is not a folder has its name."""
    if not os.path.lexists(folder):
        return False
    if not folder.is_dir() or folder.is_symlink():
        raise GridFolderError(
            message(folder, "it is not a folder", "Choose another name with --out")
        )
    return True


def inspect_folder(
    folder: Path, description: dict[str, object], cells: Sequence[Cell]
) -> FolderState:
    """What `folder` holds for this grid, without writing anything; GridFolderError when it
    cannot be used."""
    if not _check_folder(folder):
        return FolderState(False, False, ())
    has_definition = os.path.lexists(folder / GRID_FILE)
    if has_definition:
        _check_same_grid(folder, description)
    elif any(entry.name != GRID_LOCK for entry in folder.iterdir()):  # the lock is ours
        raise GridFolderError(
            message(
                folder,
                "the folder is not empty and holds no grid.json, so it is not a grid",
                "Choose a new or empty folder with --out",
            )
        )
    leftovers = [c.file_name for c in cells if os.path.lexists(partial_path(folder / c.file_name))]
    if leftovers:
        raise GridFolderError(
            message(
                folder / f"{leftovers[0]}.partial",
                "an unfinished image of an earlier run is here (and it is not removed, as this "
                "run did not make it)",
                "Delete it if no other run is writing to this folder, then run again",
            )
        )
    done = tuple(c.number for c in cells if os.path.lexists(folder / c.file_name))
    return FolderState(True, has_definition, done)


def write_grid_file(folder: Path, description: dict[str, object], *, parents: bool = False) -> None:
    """Make the folder (and, with `parents`, the folders above it) when it is not there and
    write `grid.json` in it, unless the same
    definition is already there; GridFolderError when another one is, or the file cannot be
    written."""
    try:
        folder.mkdir(parents=parents, exist_ok=True)
    except OSError as error:
        raise _write_error(folder, error) from error
    final = folder / GRID_FILE
    if os.path.lexists(final):
        _check_same_grid(folder, description)
        return
    partial = partial_path(final)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(partial, flags, _FILE_MODE)
    except FileExistsError:
        raise GridFolderError(
            message(
                partial,
                "an unfinished grid file is here",
                "Delete it if no other run is writing to this folder, then run again",
            )
        ) from None
    except OSError as error:
        raise _write_error(partial, error) from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(description, handle, indent=2)
        os.link(partial, final)  # fails when the name was taken meanwhile: nothing is replaced
    except FileExistsError:
        raise _different(folder) from None
    except OSError as error:
        if error.errno in _NO_HARD_LINKS:
            raise _no_hard_links(folder) from error
        raise _write_error(final, error) from error
    finally:
        _remove(partial)


def _remove(path: Path) -> None:
    try:
        os.unlink(path)
    except OSError:  # the file of this run, gone or not removable: the grid file is what counts
        return


def _write_error(path: Path, error: OSError) -> GridFolderError:
    return GridFolderError(
        message(
            path,
            f"the grid file cannot be written ({error.strerror})",
            "Check the free space and who may write the folder, or choose another with --out",
        )
    )


def _no_hard_links(folder: Path) -> GridFolderError:
    return GridFolderError(
        message(
            folder,
            "the folder is on a drive that does not support hard links (for example an exFAT "
            "USB stick), which the grid needs to write its files without replacing any",
            "Choose a folder on another drive with --out",
        )
    )
