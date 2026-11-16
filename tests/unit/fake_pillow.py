"""A stand-in for the few parts of Pillow the sheet script uses (the dev environment has no
Pillow, which lives only in the runtime venv): it records what is drawn and writes a small JPEG
that holds the record, so a test can read it back."""

import json
import sys
import types
import warnings
from typing import Any

import pytest

from tests.unit.png_helpers import chunk

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SOI_JFIF = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 9
EOI = b"\xff\xd9"
CHAR_WIDTH = 6


class FakePngInfo:
    def __init__(self) -> None:
        self.texts: list[tuple[str, str]] = []

    def add_text(self, key: str, value: str) -> None:
        self.texts.append((key, value))


class FakeImage:
    def __init__(
        self,
        size: tuple[int, int],
        source_error: BaseException | None = None,
        content: bytes | None = None,
    ) -> None:
        self.size = size
        self.content = content  # what `tobytes` gives: the pixels of the file, or of `frombytes`
        self.pastes: list[tuple[tuple[int, int], tuple[int, int]]] = []
        self.source_error = source_error

    def __enter__(self) -> "FakeImage":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def load(self) -> None:
        Pillow.loads += 1
        if self.source_error is not None:
            raise self.source_error

    def convert(self, mode: str) -> "FakeImage":
        return self

    def tobytes(self) -> bytes:
        if self.content is None:
            return bytes(self.size[0] * self.size[1] * 3)
        return self.content

    def resize(self, size: tuple[int, int], resample: object) -> "FakeImage":
        return FakeImage(size)

    def paste(self, tile: "FakeImage", position: tuple[int, int]) -> None:
        self.pastes.append((position, tile.size))

    def save(  # noqa: PLR0913
        self,
        target: Any,
        *,
        format: str,  # noqa: A002
        quality: int | None = None,
        pnginfo: FakePngInfo | None = None,
    ) -> None:
        if format == "PNG":
            texts = pnginfo.texts if pnginfo else []
            Pillow.pngs.append((self.size, self.content or b""))
            target.write(
                PNG_SIGNATURE
                + b"".join(chunk(b"tEXt", f"{k}\0{v}".encode()) for k, v in texts)
                + chunk(b"IDAT", self.content or b"")
            )
            return
        record = {
            "size": self.size,
            "pastes": self.pastes,
            "format": format,
            "quality": quality,
            "drawn": Pillow.drawn,
        }
        target.write(SOI_JFIF + json.dumps(record).encode() + EOI)


class FakeDraw:
    def __init__(self, image: FakeImage) -> None:
        self.image = image

    def text(self, position: tuple[int, int], text: str, *, fill: object, font: object) -> None:
        Pillow.drawn.append(["text", position, text])

    def rectangle(
        self, box: tuple[int, int, int, int], *, fill: object = None, outline: object = None
    ) -> None:
        Pillow.drawn.append(["rectangle", box] if outline is None else ["frame", box])

    def textlength(self, text: str, *, font: object) -> float:
        return float(CHAR_WIDTH * len(text))


class Pillow:
    """What the fake modules share; `install` resets it for each test."""

    drawn: list[list[object]] = []
    sizes: dict[bytes, tuple[int, int]] = {}
    pixels: dict[bytes, bytes] = {}  # the pixels of a cell file, by its content
    pngs: list[tuple[tuple[int, int], bytes]] = []  # the PNG files saved: size and content
    font_calls: list[dict[str, object]] = []
    modes: list[str] = []
    sized_fonts = True
    open_error: BaseException | None = None
    open_formats: list[object] = []
    loads = 0
    warn_on_open = False
    pixel_limit_during_open: list[object] = []


def _new(mode: str, size: tuple[int, int], color: object = None) -> FakeImage:
    return FakeImage(size)


def _open(handle: Any, formats: object = None) -> FakeImage:
    Pillow.open_formats.append(formats)
    Pillow.pixel_limit_during_open.append(sys.modules["PIL.Image"].MAX_IMAGE_PIXELS)
    if Pillow.warn_on_open:
        warnings.warn(
            "too many pixels", sys.modules["PIL.Image"].DecompressionBombWarning, stacklevel=2
        )
    data = handle.read()
    return FakeImage(
        Pillow.sizes.get(data, (1000, 1000)), Pillow.open_error, Pillow.pixels.get(data)
    )


def _frombytes(mode: str, size: tuple[int, int], data: bytes) -> FakeImage:
    Pillow.modes.append(mode)
    return FakeImage(size, content=data)


def _load_default(size: int | None = None) -> object:
    Pillow.font_calls.append({} if size is None else {"size": size})
    if size is not None and not Pillow.sized_fonts:
        raise TypeError("load_default() takes no size")  # an older Pillow
    return object()


def install(monkeypatch: pytest.MonkeyPatch) -> type[Pillow]:
    """Put the fake `PIL` in place of the real one for the test."""
    Pillow.drawn = []
    Pillow.sizes = {}
    Pillow.pixels = {}
    Pillow.pngs = []
    Pillow.modes = []
    Pillow.font_calls = []
    Pillow.sized_fonts = True
    Pillow.open_error = None
    Pillow.open_formats = []
    Pillow.loads = 0
    Pillow.warn_on_open = False
    Pillow.pixel_limit_during_open = []
    image = types.ModuleType("PIL.Image")
    image.new = _new  # type: ignore[attr-defined]
    image.open = _open  # type: ignore[attr-defined]
    image.frombytes = _frombytes  # type: ignore[attr-defined]
    image.Resampling = types.SimpleNamespace(LANCZOS="lanczos")  # type: ignore[attr-defined]
    image.DecompressionBombError = type("DecompressionBombError", (Exception,), {})  # type: ignore[attr-defined]
    image.DecompressionBombWarning = type("DecompressionBombWarning", (UserWarning,), {})  # type: ignore[attr-defined]
    image.MAX_IMAGE_PIXELS = 89478485  # type: ignore[attr-defined]
    draw = types.ModuleType("PIL.ImageDraw")
    draw.Draw = FakeDraw  # type: ignore[attr-defined]
    font = types.ModuleType("PIL.ImageFont")
    font.load_default = _load_default  # type: ignore[attr-defined]
    png = types.ModuleType("PIL.PngImagePlugin")
    png.PngInfo = FakePngInfo  # type: ignore[attr-defined]
    package = types.ModuleType("PIL")
    package.Image = image  # type: ignore[attr-defined]
    package.ImageDraw = draw  # type: ignore[attr-defined]
    package.ImageFont = font  # type: ignore[attr-defined]
    package.PngImagePlugin = png  # type: ignore[attr-defined]
    for name, module in (
        ("PIL", package),
        ("PIL.Image", image),
        ("PIL.ImageDraw", draw),
        ("PIL.ImageFont", font),
        ("PIL.PngImagePlugin", png),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return Pillow
