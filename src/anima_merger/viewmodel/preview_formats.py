"""The ready-made sizes of the Preview page (no Qt).

Three sizes around one megapixel, multiples of 32: a square (the default of `generate`), a
landscape and a portrait close to 3:2. They keep Anima where it is used most (probabile: the sizes
Anima was trained at are not published). Any other size is "custom", typed in Advanced mode.
"""

from dataclasses import dataclass
from typing import Final

from anima_merger.i18n import N_

CUSTOM: Final = "custom"
DEFAULT_FORMAT: Final = "square"


@dataclass(frozen=True)
class SizeFormat:
    key: str  # remembered between runs: never change one
    title: str  # an `N_` text: `t` translates it when it is shown
    width: int
    height: int


FORMATS: Final[tuple[SizeFormat, ...]] = (
    SizeFormat("square", N_("Square, 1024 x 1024"), 1024, 1024),
    SizeFormat("landscape", N_("Landscape, 1216 x 832"), 1216, 832),
    SizeFormat("portrait", N_("Portrait, 832 x 1216"), 832, 1216),
)


def format_of(width: int, height: int) -> str:
    """The key of the format of this size, or `CUSTOM`."""
    return next(
        (item.key for item in FORMATS if (item.width, item.height) == (width, height)), CUSTOM
    )


def size_of(key: str) -> tuple[int, int] | None:
    """The width and height of the format `key`, or None for `CUSTOM` or an unknown key."""
    return next(((item.width, item.height) for item in FORMATS if item.key == key), None)
