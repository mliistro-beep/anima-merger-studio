"""Valid PNG files with text chunks, and the metadata the generators write, for the Library
picture tests."""

import json
import struct
import zlib
from pathlib import Path

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_HEADER = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)  # 1x1, 8 bits, RGB
_PIXELS = zlib.compress(b"\x00\xff\x00\x00")


def chunk(kind: bytes, data: bytes) -> bytes:
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def text_chunk(key: str, value: str, kind: bytes = b"iTXt") -> bytes:
    name = key.encode("latin-1")
    if kind == b"tEXt":
        return chunk(kind, name + b"\0" + value.encode("latin-1"))
    if kind == b"zTXt":
        return chunk(kind, name + b"\0\0" + zlib.compress(value.encode("latin-1")))
    return chunk(kind, name + b"\0\0\0\0\0" + value.encode("utf-8"))


def png_bytes(*chunks: bytes, after: tuple[bytes, ...] = ()) -> bytes:
    """A 1x1 PNG with `chunks` before the image data and `after` behind it."""
    return (
        PNG_SIGNATURE
        + chunk(b"IHDR", _HEADER)
        + b"".join(chunks)
        + chunk(b"IDAT", _PIXELS)
        + b"".join(after)
        + chunk(b"IEND", b"")
    )


def write_png(path: Path, *chunks: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(*chunks))
    return path


def merger_texts(
    loras: dict[str, str | None], prompt: str = "1girl, smile", seed: int = 42
) -> bytes:
    """The `anima_merger_studio` chunk of this app: LoRAs by file name, with their SHA-256."""
    hashes = {name: digest for name, digest in loras.items() if digest is not None}
    settings: dict[str, object] = {
        "generator": "Anima Merger Studio",
        "version": "0.1.0",
        "request": {
            "checkpoint": "anima.safetensors",
            "loras": [{"file": name, "strength": 1.0} for name in loras],
            "prompt": prompt,
            "seed": seed,
        },
    }
    if hashes:
        settings["sha256"] = hashes
    return text_chunk("anima_merger_studio", json.dumps(settings))


def studio_texts(loras: list[str], prompt: str = "1girl\nsmile", seed: int = 7) -> bytes:
    """The `anima_lora_studio` chunk of Anima LoRA Studio: LoRAs by name, no hash."""
    entry = {
        "prompt": prompt,
        "seed": seed,
        "loras": [{"path": name, "strength": 1.0, "enabled": True} for name in loras],
    }
    return text_chunk(
        "anima_lora_studio",
        json.dumps({"generator": "Anima LoRA Studio", "version": "0.4.0", "entry": entry}),
    )
