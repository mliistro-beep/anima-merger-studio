"""The cells of a grid on their way from the app to the generation script.

Like the merge of `generate --merge` (`merge_job.py`, whose file handling is reused), the app
writes a private JSON file in the `work` folder with the cells still to make and passes its path
to the script; the app removes it when the run ends, whatever the end. The script reads it as
untrusted data: a regular file of a bounded size, no link followed, exactly a `GridJob`.

Each cell holds its full request and the texts of its PNG, so that one script run makes them all.
The job also holds the stamp of every model file (taken before the hashes): the script compares
them with the files before it loads them.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from anima_merger.core.io import short_text
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.merge_snapshot import FileStamp, verify_stamps
from anima_merger.core.messages import message
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.preview.merge_job import (
    GRID_JOB_PREFIX,
    MergeJobError,
    SourceStamp,
    create_job_file,
    read_job_bytes,
)
from anima_merger.preview.request import GenerationRequest
from anima_merger.runtime.settings import AbsolutePath

# 100 cells of two prompts of 4000 characters, repeated in the PNG texts, with room to spare
MAX_GRID_JOB_BYTES = 16 * 1024 * 1024
# What the hashes add to one cell for each file, in the texts of its PNG (64 hex digits and the
# file name, in the parameters and in the settings), so the size is checked before they are made
HASH_ALLOWANCE_BYTES = 512
_WHAT = "the grid request"
_MAX_SHOWN_PROBLEMS = 3


class PathStamp(SourceStamp):
    """The stamp of one model file (see `SourceStamp`), with its path."""

    path: AbsolutePath


class GridJobCell(BaseModel):
    """One image to make: its number in the grid, where to write it, its request and the texts
    of its PNG."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    number: int = Field(ge=1, le=MAX_CELLS)
    output: AbsolutePath
    request: GenerationRequest
    png_parameters: str
    png_settings: str


class GridJob(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    total: int = Field(ge=1, le=MAX_CELLS)  # the cells of the whole grid
    cells: tuple[GridJobCell, ...] = Field(min_length=1, max_length=MAX_CELLS)
    stamps: tuple[PathStamp, ...]


def grid_job_of(
    cells: Sequence[GridJobCell], *, total: int, stamps: Iterable[FileStamp]
) -> GridJob:
    """The job of `cells` (those still to make) of a grid of `total` cells."""
    return GridJob(
        total=total,
        cells=tuple(cells),
        stamps=tuple(
            PathStamp(path=s.path, device=s.device, inode=s.inode, size=s.size, mtime_ns=s.mtime_ns)
            for s in stamps
        ),
    )


def check_grid_job_size(job: GridJob, *, hashed_files: int = 0) -> None:
    """MergeJobError when the file of `job` would be over the limit that the script enforces
    (`MAX_GRID_JOB_BYTES`), with room for `hashed_files` hashes (one per file of each cell)."""
    size = len(job.model_dump_json()) + hashed_files * HASH_ALLOWANCE_BYTES
    if size > MAX_GRID_JOB_BYTES:
        raise MergeJobError(
            f"the grid is too large to hand to the script (about {size // 1024} KiB, and the "
            f"limit is {MAX_GRID_JOB_BYTES // 1024} KiB). Nothing was hashed or written. Shorten "
            "the prompt or use fewer cells"
        )


def create_grid_job_file(work_dir: Path, job: GridJob) -> Path:
    """The new private file of `work_dir` that carries `job` (see `create_job_file`)."""
    return create_job_file(work_dir, job, GRID_JOB_PREFIX)


def verify_grid_stamps(job: GridJob, paths: Iterable[Path]) -> None:
    """MergeJobError naming the first of `paths` that is not the file it was when the command
    started, or that the command did not stamp."""
    known = {stamp.path: stamp for stamp in job.stamps}
    for path in paths:
        stamp = known.get(path)
        if stamp is None:
            raise MergeJobError(
                message(path, "this model is not part of the grid", "Run the command again")
            )
        before = FileStamp(path, stamp.device, stamp.inode, stamp.size, stamp.mtime_ns)
        try:
            verify_stamps([before])
        except FileChanged:
            raise MergeJobError(
                message(
                    path,
                    "the file changed since the command started",
                    "Run the command again once the file is no longer being written",
                )
            ) from None


def read_grid_job_file(path: str | Path) -> GridJob:
    """The job in the file at `path`; MergeJobError when it cannot be read or is not a valid
    grid request (the message names the first wrong values)."""
    source = Path(path)
    data = read_job_bytes(source, MAX_GRID_JOB_BYTES, _WHAT)
    try:
        return GridJob.model_validate_json(data)
    except ValidationError as exc:
        found = exc.errors(include_input=False, include_url=False)
        shown = [
            ".".join(short_text(p) if isinstance(p, str) else str(p) for p in item["loc"])
            + f": {item['msg']}"
            for item in found[:_MAX_SHOWN_PROBLEMS]
        ]
        raise MergeJobError(
            message(
                source,
                f"it is not a valid grid request ({'; '.join(shown)})",
                "Run the command again: the app makes this file for each run",
            )
        ) from exc
