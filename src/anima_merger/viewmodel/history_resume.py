"""What the History can do again with an entry (no Qt).

Load into the page: an operation whose file stores its recipe (merge, bake, lora-merge,
lora-resize, extract, compat-fix) is loaded back into its own page from the first model it wrote
that is still there, as Load recipe... does; the page checks the files and their hashes.

Resume: a grid, a block analysis or an exploration whose folder still holds its `grid.json` and
lacks some images is queued again with the same command line, run in the folder it was typed in
(the line may hold relative paths). The command itself skips the images already there and
refuses a folder whose definition or model files changed, so nothing here checks them again.
The folder is the `--out` of the line, or else the folder of the images it wrote: then `--out` is
added, as a run without it makes a new folder each time. An exploration that drew its explore
seed at start gets it back from `grid.json`. A queue of grids (`--queue`) is left to the terminal:
its folders are in its file. `load_target` and `grid_resume` read the disk: call them off the
window's thread.
"""

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.history.model import HistoryEntry
from anima_merger.i18n import N_, t, tn
from anima_merger.jobs.spec import JobSpec
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.preview.grid_folder import GRID_FILE, MAX_GRID_FILE_BYTES
from anima_merger.preview.merge_job import MergeJobError, read_job_bytes

MODEL_SUFFIX: Final = ".safetensors"
# The operations whose page loads the recipe of the file they wrote: command -> page key.
_PAGES: Final = {
    command: command
    for command in ("merge", "bake", "lora-merge", "lora-resize", "extract", "compat-fix")
}
RESUME_TITLES: Final = {
    "grid": N_("Resume the grid"),
    "blocks": N_("Resume the analysis"),
    "explore": N_("Resume the exploration"),
}
_OUT, _SEED, _QUEUE, _END = "--out", "--explore-seed", "--queue", "--"

type GridCells = tuple[tuple[str, ...], int | None]  # the cell file names, the explore seed


@dataclass(frozen=True)
class GridResume:
    """A run to queue again: its folder, how many of its images are missing, the command line
    and the folder to run it in."""

    folder: Path
    missing: int
    total: int
    args: tuple[str, ...]
    cwd: Path


def resume_title(command: str) -> str:
    """The words of the Resume button of a run of `command` (a key of `RESUME_TITLES`)."""
    return t(RESUME_TITLES[command])


def page_of(command: str) -> str | None:
    """The key of the page that loads the recipe of what `command` wrote, or None."""
    return _PAGES.get(command)


def _is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:  # a path the system refuses: not there
        return False


def load_target(entry: HistoryEntry) -> Path | None:
    """The model written by `entry` to load into its page: the first one still there, or None
    (looks at the disk)."""
    if page_of(entry.command) is None:
        return None
    return next(
        (
            output.path
            for output in entry.outputs
            if output.path.suffix.lower() == MODEL_SUFFIX and _is_file(output.path)
        ),
        None,
    )


def _options(args: tuple[str, ...]) -> tuple[str, ...]:
    """The arguments before `--` (after it everything is a positional)."""
    return args[: args.index(_END)] if _END in args else args


def _value(args: tuple[str, ...], name: str) -> str | None:
    """The value of the option `name` as the parser reads it: the last one given, as
    `--name=value` or `--name value`; None when it is not given, or has no usable value (empty,
    or another option)."""
    options = _options(args)
    found: str | None = None
    for index, arg in enumerate(options):
        if arg.startswith(f"{name}="):
            found = arg[len(name) + 1 :]
        elif arg == name:
            found = options[index + 1] if index + 1 < len(options) else ""
    if not found or found.startswith("-"):
        return None
    return found


def _given(args: tuple[str, ...], name: str) -> bool:
    return any(arg == name or arg.startswith(f"{name}=") for arg in _options(args))


def _with_options(args: tuple[str, ...], added: list[str]) -> tuple[str, ...]:
    """`args` with `added` put before `--`, so that they stay options."""
    if _END not in args:
        return (*args, *added)
    end = args.index(_END)
    return (*args[:end], *added, *args[end:])


def _exists(path: Path) -> bool:
    try:
        return os.path.lexists(path)
    except (OSError, ValueError):
        return False


def _folder(entry: HistoryEntry) -> Path | None:
    out = _value(entry.args, _OUT)
    if out is not None:
        return Path(os.path.abspath(entry.cwd / out))
    for output in entry.outputs:  # a run without --out: the folder of its images
        if _exists(output.path.parent / GRID_FILE):
            return output.path.parent
    return None


def _plain_name(value: object) -> str | None:
    """A file name of a cell: a plain name in the folder, never a path."""
    if not isinstance(value, str) or "\x00" in value or "\\" in value:
        return None
    if value in ("", ".", "..") or Path(value).name != value:
        return None
    return value


def _explore_seed(stored: dict[str, object]) -> tuple[bool, int | None]:
    """(valid, seed) of the explore part of the definition; no part is valid, with no seed."""
    definition = stored.get("definition")
    explore = definition.get("explore") if isinstance(definition, dict) else None
    if explore is None:
        return True, None
    seed = explore.get("seed") if isinstance(explore, dict) else None
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= MAX_RANDOM_SEED:
        return False, None  # the command would refuse it after the question
    return True, seed


def _cells_and_seed(stored: object) -> GridCells | None:
    """The file names of the cells and the explore seed of `grid.json`, or None when it does
    not have that shape."""
    if not isinstance(stored, dict) or not isinstance(stored.get("cells"), list):
        return None
    names = tuple(
        _plain_name(cell.get("file")) if isinstance(cell, dict) else None
        for cell in stored["cells"]
    )
    valid, seed = _explore_seed(stored)
    if not names or len(names) > MAX_CELLS or not valid:
        return None
    plain = tuple(name for name in names if name is not None)
    return (plain, seed) if len(plain) == len(names) else None


def _read_grid(folder: Path) -> GridCells | None:
    try:
        data = read_job_bytes(folder / GRID_FILE, MAX_GRID_FILE_BYTES, "the grid file")
        return _cells_and_seed(json.loads(data))
    except (MergeJobError, ValueError, RecursionError):
        return None


def _damaged(folder: Path) -> str:
    return t(
        "The {name} of {folder} cannot be read (damaged, or not made by this app), so this run "
        "cannot be resumed. Make it again in a new folder.",
        name=GRID_FILE,
        folder=str(folder),
    )


def _not_resumable(entry: HistoryEntry, folder: Path | None) -> str | None:
    """Why the run cannot be resumed before its grid file is read, or None."""
    if _given(entry.args, _QUEUE):
        return t(
            "This run made a queue of grids (--queue), whose folders are in its file. To resume "
            "it, run the same command again in a terminal (Copy the command): the grids that "
            "are complete are skipped."
        )
    if folder is None:
        return t(
            "The folder of this run is not known (it was not given with --out and no image was "
            "written), so it cannot be resumed."
        )
    if not _exists(folder / GRID_FILE):
        return t(
            "{folder} holds no {name} any more (moved or deleted), so this run cannot be resumed.",
            folder=str(folder),
            name=GRID_FILE,
        )
    return None


def grid_resume(entry: HistoryEntry) -> GridResume | str | None:
    """How to resume `entry`: None when it is not a grid, a block analysis or an exploration,
    the reason when it cannot be resumed, else the run to queue. Looks at the disk."""
    if entry.command not in RESUME_TITLES:
        return None
    folder = None if _given(entry.args, _QUEUE) else _folder(entry)
    reason = _not_resumable(entry, folder)
    if reason is not None or folder is None:
        return reason
    read = _read_grid(folder)
    if read is None or (entry.command == "explore" and read[1] is None):
        return _damaged(folder)
    names, seed = read
    missing = sum(1 for name in names if not _exists(folder / name))
    if not missing:
        return t("All the images of this run are in its folder: there is nothing to resume.")
    added = [] if _given(entry.args, _OUT) else [f"{_OUT}={folder}"]
    if seed is not None and not _given(entry.args, _SEED):
        added.append(f"{_SEED}={seed}")
    return GridResume(
        folder=folder,
        missing=missing,
        total=len(names),
        args=_with_options(entry.args, added),
        cwd=entry.cwd,
    )


def resume_question(resume: GridResume) -> str:
    """The question asked before the run is queued again."""
    return tn(
        "Resume this run in {folder}? {count} of its {total} images is missing: only that one "
        "is made, the images already there stay. The job is added to the Queue.",
        "Resume this run in {folder}? {count} of its {total} images are missing: only those "
        "are made, the images already there stay. The job is added to the Queue.",
        resume.missing,
        folder=str(resume.folder),
        total=resume.total,
    )


def resume_job(resume: GridResume) -> JobSpec:
    """The job that resumes the run, in the folder it was typed in."""
    return JobSpec(t("Resume {folder}", folder=resume.folder.name), resume.args, cwd=resume.cwd)
