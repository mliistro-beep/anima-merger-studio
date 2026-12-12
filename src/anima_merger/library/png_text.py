"""The text chunks of a PNG file (`tEXt`, `zTXt`, `iTXt`), read without decoding the image.

Generators keep their settings there: this app (`anima_merger_studio`), Anima LoRA Studio
(`anima_lora_studio`), A1111 and Forge (`parameters`). Only the chunks before the image data are
read, where these programs write them, so a large image costs a few small reads. Every file is
untrusted: a chunk longer than `MAX_TEXT_BYTES`, or a compressed text that would grow past it,
is skipped; at most `MAX_CHUNKS` chunks are looked at; a damaged or cut file gives the texts read
before the damage. Bytes that are not text in their encoding are replaced, never fatal.
"""

import zlib
from pathlib import Path
from typing import BinaryIO, Final

MAX_TEXT_BYTES: Final = 1 << 20
MAX_TOTAL_BYTES: Final = 4 << 20  # of all the text chunks of one file together
MAX_CHUNKS: Final = 256
PNG_SIGNATURE: Final = b"\x89PNG\r\n\x1a\n"

_CHUNK_HEAD: Final = 8  # length (4 bytes) and kind (4 bytes)
_CHECKSUM: Final = 4
_IMAGE_STARTS: Final = (b"IDAT", b"IEND")
_TEXT_KINDS: Final = (b"tEXt", b"zTXt", b"iTXt")


def _inflate(data: bytes) -> bytes | None:
    """`data` decompressed, or None when it is not zlib data or grows past the limit."""
    unpacker = zlib.decompressobj()
    try:
        out = unpacker.decompress(data, MAX_TEXT_BYTES)
    except zlib.error:
        return None
    return None if unpacker.unconsumed_tail or not unpacker.eof else out


def _international(rest: bytes) -> str | None:
    """The text of an `iTXt` chunk after its key: flag, method, language, translated key."""
    if len(rest) < 2:
        return None
    compressed, body = rest[0] == 1, rest[2:]
    parts = body.split(b"\0", 2)
    if len(parts) < 3:
        return None
    text = _inflate(parts[2]) if compressed else parts[2]
    return None if text is None else text.decode("utf-8", errors="replace")


def _decoded(kind: bytes, body: bytes) -> tuple[str, str] | None:
    key, separator, rest = body.partition(b"\0")
    if not separator or not key:
        return None
    if kind == b"tEXt":
        text: str | None = rest.decode("latin-1")
    elif kind == b"zTXt":
        raw = _inflate(rest[1:])
        text = None if raw is None else raw.decode("latin-1")
    else:
        text = _international(rest)
    return None if text is None else (key.decode("latin-1"), text)


def _texts(handle: BinaryIO, keys: frozenset[str] | None) -> dict[str, str]:
    texts: dict[str, str] = {}
    budget = MAX_TOTAL_BYTES
    if handle.read(len(PNG_SIGNATURE)) != PNG_SIGNATURE:
        return texts
    for _ in range(MAX_CHUNKS):
        head = handle.read(_CHUNK_HEAD)
        if len(head) < _CHUNK_HEAD or head[4:] in _IMAGE_STARTS:
            break
        length, kind = int.from_bytes(head[:4], "big"), head[4:]
        if kind not in _TEXT_KINDS or length > min(MAX_TEXT_BYTES, budget):
            handle.seek(length + _CHECKSUM, 1)
            continue
        body = handle.read(length)
        if len(body) < length:
            break  # a cut file
        handle.seek(_CHECKSUM, 1)
        budget -= length
        found = _decoded(kind, body)
        if found is not None and (keys is None or found[0] in keys):
            texts.setdefault(*found)
    return texts


def read_png_texts(path: Path, keys: frozenset[str] | None = None) -> dict[str, str]:
    """The texts of the PNG at `path` by key (the first of a key wins; only `keys` when given);
    OSError when the file cannot be opened or read."""
    with path.open("rb") as handle:
        return _texts(handle, keys)
