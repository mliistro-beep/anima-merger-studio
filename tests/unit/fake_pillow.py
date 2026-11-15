"""A stand-in for the few parts of Pillow the sheet script uses (the dev environment has no
Pillow, which lives only in the runtime venv): it records what is drawn and writes a small JPEG
that holds the record, so a test can read it back."""

import json
import sys
import types
import warnings
from typing import Any

import pytest

SOI_JFIF = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 9
EOI = b"\xff\xd9"
CHAR_WIDTH = 6


class FakeImage:
    def __init__(self, size: tuple[int, int], source_error: BaseException | None = None) -> None:
        self.size = size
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

    def resize(self, size: tuple[int, int], resample: object) -> "FakeImage":
        return FakeImage(size)

    def paste(self, tile: "FakeImage", position: tuple[int, int]) -> None:
        self.pastes.append((position, tile.size))

    def save(self, target: Any, *, format: str, quality: int) -> None:  # noqa: A002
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

    def rectangle(self, box: tuple[int, int, int, int], *, fill: object) -> None:
        Pillow.drawn.append(["rectangle", box])

    def textlength(self, text: str, *, font: object) -> float:
        return float(CHAR_WIDTH * len(text))


class Pillow:
    """What the fake modules share; `install` resets it for each test."""

    drawn: list[list[object]] = []
    sizes: dict[bytes, tuple[int, int]] = {}
    font_calls: list[dict[str, object]] = []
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
    return FakeImage(Pillow.sizes.get(data, (1000, 1000)), Pillow.open_error)


def _load_default(size: int | None = None) -> object:
    Pillow.font_calls.append({} if size is None else {"size": size})
    if size is not None and not Pillow.sized_fonts:
        raise TypeError("load_default() takes no size")  # an older Pillow
    return object()


def install(monkeypatch: pytest.MonkeyPatch) -> type[Pillow]:
    """Put the fake `PIL` in place of the real one for the test."""
    Pillow.drawn = []
    Pillow.sizes = {}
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
    image.Resampling = types.SimpleNamespace(LANCZOS="lanczos")  # type: ignore[attr-defined]
    image.DecompressionBombError = type("DecompressionBombError", (Exception,), {})  # type: ignore[attr-defined]
    image.DecompressionBombWarning = type("DecompressionBombWarning", (UserWarning,), {})  # type: ignore[attr-defined]
    image.MAX_IMAGE_PIXELS = 89478485  # type: ignore[attr-defined]
    draw = types.ModuleType("PIL.ImageDraw")
    draw.Draw = FakeDraw  # type: ignore[attr-defined]
    font = types.ModuleType("PIL.ImageFont")
    font.load_default = _load_default  # type: ignore[attr-defined]
    package = types.ModuleType("PIL")
    package.Image = image  # type: ignore[attr-defined]
    package.ImageDraw = draw  # type: ignore[attr-defined]
    package.ImageFont = font  # type: ignore[attr-defined]
    for name, module in (
        ("PIL", package),
        ("PIL.Image", image),
        ("PIL.ImageDraw", draw),
        ("PIL.ImageFont", font),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return Pillow
