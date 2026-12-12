"""The files of a sheet: how a sheet is written and replaced, and how a cell is read.

A sheet is written as `NAME.jpg.partial` and given its name when it is complete. The app marks
its sheets with a JPEG comment (`with_mark`), so that a second run may replace the sheet it made
before (it is ours, the same grid) but never a file that is not one: a picture of the user with
the name `sheet.jpg`, a folder, a link. The same is true of `NAME.jpg.partial`: an unfinished
sheet that a stopped run left (empty or marked) is replaced, any other file with that name is
kept and refused. Between the check and the rename another program could take the name: that is
accepted, as the grid folder is written by the app alone.

Standard library only (the Pillow part is `runtime_scripts/sheet_draw.py`).
"""

import contextlib
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message
from anima_merger.core.run_notes import note_written
from anima_merger.preview.request import MAX_SIDE
from anima_merger.preview.script_run import PartialExists, create_partial, partial_path

# What a cell image may be when it is read back (the sheet and the scores of `blocks`)
MAX_CELL_BYTES = 64 * 1024 * 1024
MAX_CELL_SIDE = MAX_SIDE  # the longest side `generate` allows
MAX_CELL_PIXELS = MAX_SIDE * MAX_SIDE  # a cell has no more pixels than the largest it can make
SHEET_MARK = b"Anima Merger Studio grid sheet"
HEAD_BYTES = 4096
_SOI = b"\xff\xd8"
_APP0 = b"\xff\xe0"
_COM = b"\xff\xfe"
_LENGTH_BYTES = 2
_MARKER_BYTES = 2
_COMMENT = _COM + (len(SHEET_MARK) + _LENGTH_BYTES).to_bytes(_LENGTH_BYTES, "big") + SHEET_MARK


class SheetError(AnimaMergerError):
    """A sheet cannot be written; the message says what to do."""


def _after_header(data: bytes) -> int:
    """Where the comment goes: after the start of the image and its JFIF segment (the segment
    that must come first)."""
    position = len(_SOI)
    if data[position : position + _MARKER_BYTES] == _APP0:
        length = int.from_bytes(data[position + _MARKER_BYTES : position + 4], "big")
        position += _MARKER_BYTES + length
    return position


def with_mark(jpeg: bytes) -> bytes:
    """`jpeg` with the comment that says the app made it; SheetError when it is not a JPEG."""
    if not jpeg.startswith(_SOI):
        raise SheetError("The sheet was not made as a JPEG image. Run the command again")
    position = _after_header(jpeg)
    return jpeg[:position] + _COMMENT + jpeg[position:]


def is_our_sheet(head: bytes) -> bool:
    """True when `head` (the first bytes of a file) is a JPEG that carries the mark."""
    if not head.startswith(_SOI):
        return False
    position = _after_header(head)
    return head[position : position + len(_COMMENT)] == _COMMENT


def is_cut_of_our_header(head: bytes) -> bool:
    """True when `head` ends before the end of the mark and what it holds is the beginning of
    the header of our sheets (start of the image, the JFIF segment, our comment): the file of a
    run that was stopped while it wrote."""
    if len(head) <= len(_SOI):
        return _SOI.startswith(head)
    if not head.startswith(_SOI):
        return False
    rest = head[len(_SOI) :]
    if rest[:_MARKER_BYTES] != _APP0:
        return _COMMENT.startswith(rest) or _APP0.startswith(rest)
    if len(rest) < _MARKER_BYTES + _LENGTH_BYTES:
        return True
    end = _MARKER_BYTES + int.from_bytes(rest[_MARKER_BYTES : _MARKER_BYTES + _LENGTH_BYTES], "big")
    return len(rest) <= end or _COMMENT.startswith(rest[end:])


def head_of(path: Path) -> bytes | None:
    """The first bytes of the regular file `path`, or None when it is not one (a link is not
    followed, and a pipe is not waited for)."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        return os.read(descriptor, HEAD_BYTES)
    finally:
        os.close(descriptor)


def _foreign(path: Path) -> SheetError:
    return SheetError(
        message(
            path,
            "a file or folder with this name is already here and this app did not make it as a "
            "sheet, so it was not replaced",
            "Move or rename it, then run the command again",
        )
    )


def check_destination(final: Path) -> None:
    """SheetError when `final` exists and is not a sheet this app made."""
    if not os.path.lexists(final):
        return
    head = head_of(final)
    if head is None or not is_our_sheet(head):
        raise _foreign(final)


def _create(partial: Path) -> BinaryIO:
    try:
        return create_partial(partial)
    except OSError as error:
        raise SheetError(
            message(
                partial,
                f"the sheet cannot be written ({error.strerror})",
                "Check the free space and who may write the folder",
            )
        ) from error


def _clear_stale(partial: Path) -> None:
    """Remove the unfinished sheet of an earlier run (empty, cut inside our header, or marked);
    SheetError for any other file."""
    head = head_of(partial)
    if head is None or (head and not (is_our_sheet(head) or is_cut_of_our_header(head))):
        raise _foreign(partial)
    os.unlink(partial)


def open_partial(final: Path) -> BinaryIO:
    """The new file where the sheet `final` is written before it gets its name. An unfinished
    sheet of an earlier run is replaced; any other file there is kept and SheetError says so."""
    partial = partial_path(final)
    try:
        return _create(partial)
    except PartialExists:
        _clear_stale(partial)
    try:
        return _create(partial)
    except PartialExists:  # taken again meanwhile
        raise _foreign(partial) from None


def publish(partial: Path, final: Path) -> None:
    """Give the finished `partial` the name `final`, replacing our own earlier sheet; SheetError
    when another file has the name or the rename fails."""
    check_destination(final)
    try:
        os.replace(partial, final)
    except OSError as error:
        raise SheetError(
            message(
                final,
                f"the sheet cannot be written ({error.strerror})",
                "Check the free space and who may write the folder",
            )
        ) from error
    note_written(final)


@contextlib.contextmanager
def open_cell(path: Path, *, limit: int) -> Iterator[BinaryIO | None]:
    """The image of a cell opened for reading, or None when it is not there or not a regular
    file of at most `limit` bytes (a link is not followed): the sheet shows it as missing."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        yield None
        return
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(descriptor)
        usable = stat.S_ISREG(info.st_mode) and info.st_size <= limit
        yield handle if usable else None
