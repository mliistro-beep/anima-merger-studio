"""Small PNG byte strings with real chunks, for the tests of the files `blocks` writes."""

import struct
import zlib

from anima_merger.preview.blocks_files import DIFF_MARK, MARK_KEY, PNG_SIGNATURE

IHDR = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)


def chunk(kind: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + kind
        + data
        + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    )


def png(*extra: bytes, key: bytes = MARK_KEY, mark: bytes | None = DIFF_MARK) -> bytes:
    """A PNG: IHDR, the text chunk `key` = `mark` (none when `mark` is None), `extra` chunks."""
    text = [] if mark is None else [chunk(b"tEXt", key + b"\0" + mark)]
    return (
        PNG_SIGNATURE
        + chunk(b"IHDR", IHDR)
        + b"".join(text)
        + b"".join(extra)
        + chunk(b"IEND", b"")
    )
