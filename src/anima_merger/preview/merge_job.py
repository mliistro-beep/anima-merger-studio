"""The merge of `generate --merge` on its way from the app to the generation script.

The app writes the merge (sources, method, weights, bounds, new-blocks mode, block count) as a
JSON file in the `work` folder of the data folder, and passes its path on the command line of the
script. The file is created as a new private file that this call creates (a name that is taken, a
link included, is never written through), and the app removes it when the run ends, whatever the
end. The script reads it as untrusted data: a regular file of a bounded size, read without
following a link, that must be exactly a `MergeJob` (strict, no unknown fields). Where each
value comes from is in `core.weights_options` and `core.merge_request`.

The job also carries the stamp (device, inode, size, time) of each source, taken before the hashes;
the script compares them with the files before it merges. A run that ended without removing its
file leaves it behind: the next merge run removes the ones older than a day.
"""

import os
import secrets
import stat
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.merge_snapshot import FileStamp, verify_stamps
from anima_merger.core.messages import message
from anima_merger.preview.request import MAX_BLOCKS, MergeUse
from anima_merger.preview.vram_profile import MIN_BLOCKS

MAX_JOB_BYTES = 256 * 1024  # a weights text of 20000 characters and 26 paths fit many times over
JOB_PREFIX = "merge-"
GRID_JOB_PREFIX = "grid-"  # the job file of `grid` (`grid_job.py`) is swept with these
JOB_SUFFIX = ".json"
_TOKEN_BYTES = 8
STALE_AFTER_SECONDS = 24 * 60 * 60  # an earlier run that ended without removing its file
_MAX_SHOWN_PROBLEMS = 3
_MAX_STAT = 2**64  # a bound for the numbers of os.stat that a file of the job may hold
_FOLDER_MODE = 0o700
_FILE_MODE = 0o600


class MergeJobError(AnimaMergerError):
    """The file that carries the merge cannot be made or read; the message says what to do."""


class SourceStamp(BaseModel):
    """What `os.stat` said about a source when the command started (`core.merge_snapshot`); the
    script compares it with the file before it merges."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    device: int = Field(ge=0, lt=_MAX_STAT)
    inode: int = Field(ge=0, lt=_MAX_STAT)
    size: int = Field(ge=0, lt=_MAX_STAT)
    mtime_ns: int = Field(ge=-_MAX_STAT, lt=_MAX_STAT)


class MergeJob(MergeUse):
    """What the script needs to merge: the merge, the block count of model A and the stamp of
    each source (in the order of the sources), taken before the hashes."""

    blocks: int = Field(ge=MIN_BLOCKS, le=MAX_BLOCKS)
    stamps: tuple[SourceStamp, ...]

    @model_validator(mode="after")
    def _one_stamp_per_source(self) -> Self:
        if len(self.stamps) != len(self.sources):
            raise ValueError("there must be one stamp per source")
        return self


def stamps_of(taken: Iterable[FileStamp]) -> tuple[SourceStamp, ...]:
    """The stamps of the job from those taken by `core.merge_snapshot.take_stamps`."""
    return tuple(
        SourceStamp(device=s.device, inode=s.inode, size=s.size, mtime_ns=s.mtime_ns) for s in taken
    )


def merge_job_of(use: MergeUse, *, blocks: int, stamps: tuple[SourceStamp, ...]) -> MergeJob:
    """The job of `use` for a model A of `blocks` blocks, with the stamps of its sources."""
    values = {name: getattr(use, name) for name in MergeUse.model_fields}
    return MergeJob(**values, blocks=blocks, stamps=stamps)


def verify_job_stamps(job: MergeJob) -> None:
    """Raise MergeJobError naming the first source that is not the file it was when the command
    started (or is gone)."""
    for path, stamp in zip(job.sources, job.stamps, strict=True):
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


def create_job_file(work_dir: Path, job: BaseModel, prefix: str = JOB_PREFIX) -> Path:
    """Write `job` to a new file of `work_dir` (made when it is not there) and return its path;
    its name starts with `prefix`.

    The file is new and private (mode 0600); MergeJobError when the folder or the file cannot
    be made. Nothing is left behind on failure."""
    try:
        work_dir.mkdir(mode=_FOLDER_MODE, parents=True, exist_ok=True)
    except OSError as error:
        raise MergeJobError(
            message(
                work_dir,
                f"the folder for temporary files cannot be made or used ({error.strerror})",
                "Check that the data folder can be written, or choose another one in the "
                "settings (the 'work' folder is inside it)",
            )
        ) from error
    text = job.model_dump_json()  # before the file exists: a failure here leaves nothing behind
    path = work_dir / f"{prefix}{secrets.token_hex(_TOKEN_BYTES)}{JOB_SUFFIX}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags, _FILE_MODE)
    except FileExistsError:
        raise MergeJobError(
            message(path, "a file with this name already exists", "Run the command again")
        ) from None
    except OSError as error:
        raise _write_error(path, error) from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as error:
        remove_job_file(path)
        raise _write_error(path, error) from error
    return path


def _is_stale(entry: os.DirEntry[str], limit: float) -> bool:
    """A regular file (a link is never followed) named like a job file, older than `limit`."""
    named = entry.name.startswith((JOB_PREFIX, GRID_JOB_PREFIX))
    if not (named and entry.name.endswith(JOB_SUFFIX)):
        return False
    try:
        info = entry.stat(follow_symlinks=False)
    except OSError:  # gone meanwhile: nothing to remove
        return False
    return stat.S_ISREG(info.st_mode) and info.st_mtime < limit


def remove_stale_job_files(work_dir: Path, *, now: float | None = None) -> list[Path]:
    """Remove the job files that an earlier run left behind (older than a day) and return those
    that could not be removed. Only regular files named `merge-*.json` or
    `grid-*.json` are touched; anything else in the folder, and every link, is left
    alone. A folder that is not there or cannot be
    listed has nothing to remove here (`create_job_file` says if it cannot be used)."""
    limit = (time.time() if now is None else now) - STALE_AFTER_SECONDS
    try:
        with os.scandir(work_dir) as entries:
            stale = [Path(entry.path) for entry in entries if _is_stale(entry, limit)]
    except OSError:
        return []
    failed = []
    for path in stale:
        try:
            os.unlink(path)
        except FileNotFoundError:
            continue
        except OSError:
            failed.append(path)
    return failed


def _write_error(path: Path, error: OSError) -> MergeJobError:
    return MergeJobError(
        message(
            path,
            f"the file that carries the merge cannot be written ({error.strerror})",
            "Check the free space and who may write the data folder",
        )
    )


def remove_job_file(path: Path) -> bool:
    """Remove the file this run made; True when it is gone, False when it could not be removed."""
    try:
        os.unlink(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    return True


_APP_FILE_ADVICE = "Run the command again: the app makes this file for each run"


def _unreadable(
    path: Path, why: str, what: str = "the merge request", advice: str = _APP_FILE_ADVICE
) -> MergeJobError:
    return MergeJobError(message(path, f"{what} cannot be read ({why})", advice))


def read_job_bytes(
    path: Path,
    limit: int = MAX_JOB_BYTES,
    what: str = "the merge request",
    advice: str = _APP_FILE_ADVICE,
) -> bytes:
    """The bytes of the file at `path`: a regular file of at most `limit` bytes, opened without
    following a link; MergeJobError otherwise, ending with `advice` (by default the advice for
    the job files the app makes; give your own for a file the user wrote)."""
    # O_NONBLOCK: opening a FIFO put in its place must not wait for a writer (it is refused below)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise _unreadable(path, error.strerror or "it cannot be opened", what, advice) from error
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise _unreadable(path, "it is not a file", what, advice)
        if info.st_size > limit:
            raise _unreadable(path, "it is too large", what, advice)
        with os.fdopen(descriptor, "rb", closefd=False) as handle:
            return handle.read(limit + 1)
    except OSError as error:
        raise _unreadable(path, error.strerror or "it cannot be read", what, advice) from error
    finally:
        os.close(descriptor)


def read_job_file(path: str | Path) -> MergeJob:
    """The job in the file at `path`; MergeJobError when it cannot be read or is not a valid
    merge request (the message names the first wrong values)."""
    source = Path(path)
    data = read_job_bytes(source)
    try:
        return MergeJob.model_validate_json(data)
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
                f"it is not a valid merge request ({'; '.join(shown)})",
                "Run the command again: the app makes this file for each run",
            )
        ) from exc
