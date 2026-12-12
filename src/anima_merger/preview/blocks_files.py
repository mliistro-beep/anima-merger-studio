"""The files `blocks` writes in the grid folder besides the sheet: the difference images
(`diff_NN.png`) and `blocks.csv`.

Each is written as `NAME.partial` and given its name when complete. A second run may replace what
this app made before but never a file that is not one: a picture or a table of the user with the
same name, a folder, a link. What is ours is told by the file itself, as for the sheet
(`grid_sheet_files.py`): a difference image is a PNG with a `tEXt` chunk `Software` that holds
`DIFF_MARK` (found by reading the chunks of the first bytes), and `blocks.csv` starts with its
header line. An unfinished `NAME.partial` is deleted only when it carries the same mark; any other
file with that name is left as it is and refused, naming it (leftovers are reported, not deleted).
A name that is free is taken with a hard link, which fails when the name is taken meanwhile, so a
file of the user is never overwritten; only our own earlier file is replaced by a rename.

Standard library only (the Pillow part is `runtime_scripts/blocks_draw.py`).
"""

import contextlib
import os
import struct
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message
from anima_merger.core.run_notes import note_written
from anima_merger.preview.blocks_scores import CSV_HEADER
from anima_merger.preview.grid_sheet_files import head_of
from anima_merger.preview.script_run import (
    ImageExists,
    PartialExists,
    create_partial,
    give_name,
    partial_path,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DIFF_MARK = b"Anima Merger Studio blocks difference"
MARK_KEY = b"Software"
CSV_FILE = "blocks.csv"
_CSV_START = (CSV_HEADER + "\n").encode()
_CHUNK_HEAD = 8  # the length (4 bytes) and the type (4 bytes) of a PNG chunk
_CHUNK_TAIL = 4  # the checksum
_TEXT_CHUNK = b"tEXt"
_WRITE_ADVICE = "Check the free space and who may write the folder"


class BlocksFileError(AnimaMergerError):
    """A file of `blocks` cannot be written; the message says what to do."""


@dataclass(frozen=True)
class FileKind:
    """What tells that a file is ours: `is_ours` looks at its first bytes."""

    noun: str
    is_ours: Callable[[bytes], bool]


def _error_text(error: OSError) -> str:
    return error.strerror or str(error)


def _is_our_diff(head: bytes) -> bool:
    """A PNG whose `tEXt` chunk `Software` (among the chunks that fit in `head`) is the mark."""
    if not head.startswith(PNG_SIGNATURE):
        return False
    position = len(PNG_SIGNATURE)
    while position + _CHUNK_HEAD <= len(head):
        (length,) = struct.unpack(">I", head[position : position + 4])
        kind = head[position + 4 : position + _CHUNK_HEAD]
        end = position + _CHUNK_HEAD + length
        if end + _CHUNK_TAIL > len(head):
            return False
        if kind == _TEXT_CHUNK:
            key, _, value = head[position + _CHUNK_HEAD : end].partition(b"\0")
            if key == MARK_KEY and value == DIFF_MARK:
                return True
        position = end + _CHUNK_TAIL
    return False


def _is_our_csv(head: bytes) -> bool:
    return head.startswith(_CSV_START)


DIFF_KIND = FileKind("difference image", _is_our_diff)
CSV_KIND = FileKind("table of scores", _is_our_csv)


def _foreign(path: Path, kind: FileKind) -> BlocksFileError:
    return BlocksFileError(
        message(
            path,
            f"a file or folder with this name is already here and this app did not make it as "
            f"a {kind.noun}, so it was not replaced",
            "Move or rename it, then run the command again",
        )
    )


def _foreign_partial(path: Path, kind: FileKind) -> BlocksFileError:
    return BlocksFileError(
        message(
            path,
            f"an unfinished file with this name is already here and it is not marked as a "
            f"{kind.noun} of this app (a stopped run, or a file of yours), so it was not "
            "deleted",
            "Remove or move it yourself, then run the command again",
        )
    )


def _check_destination(final: Path, kind: FileKind) -> bool:
    """Whether `final` is an earlier file of ours; BlocksFileError when it is something else."""
    if not os.path.lexists(final):
        return False
    head = head_of(final)
    if head is None or not kind.is_ours(head):
        raise _foreign(final, kind)
    return True


def _create(partial: Path) -> BinaryIO:
    try:
        return create_partial(partial)
    except OSError as error:
        raise BlocksFileError(
            message(partial, f"it cannot be written ({_error_text(error)})", _WRITE_ADVICE)
        ) from error


def _open_partial(final: Path, kind: FileKind) -> BinaryIO:
    partial = partial_path(final)
    try:
        return _create(partial)
    except PartialExists:
        head = head_of(partial)
        if head is None or not kind.is_ours(head):
            raise _foreign_partial(partial, kind) from None
        os.unlink(partial)
    try:
        return _create(partial)
    except PartialExists:  # taken again meanwhile
        raise _foreign_partial(partial, kind) from None


def _publish(partial: Path, final: Path, kind: FileKind, *, replace: bool) -> None:
    if replace:
        os.replace(partial, final)  # our own earlier file, checked just before
        return
    try:
        give_name(partial, final)  # a link: it fails when the name is taken meanwhile
    except ImageExists:
        raise _foreign(final, kind) from None


def write_file(final: Path, data: bytes, kind: FileKind) -> None:
    """Write `data` as `final` through its partial file, replacing only a file of this app of
    the same `kind`; BlocksFileError otherwise. Nothing is left behind on a failure."""
    _check_destination(final, kind)
    partial = partial_path(final)
    handle = _open_partial(final, kind)
    try:
        with handle:
            handle.write(data)
        replace = _check_destination(final, kind)
        _publish(partial, final, kind, replace=replace)
        note_written(final)
    except OSError as error:
        _remove(partial)
        raise BlocksFileError(
            message(final, f"it cannot be written ({_error_text(error)})", _WRITE_ADVICE)
        ) from error
    except BaseException:
        _remove(partial)
        raise


def _remove(partial: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        os.unlink(partial)
