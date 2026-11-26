"""The ready-made sizes of the Preview page: around one megapixel, in the comfort zone of Anima."""

import pytest

from anima_merger.preview.request import MAX_SIDE, MIN_SIDE
from anima_merger.preview.vram_profile import PIXELS_PER_MEGAPIXEL, SIDE_STEP
from anima_merger.viewmodel.preview_formats import (
    CUSTOM,
    DEFAULT_FORMAT,
    FORMATS,
    format_of,
    size_of,
)


def test_there_are_a_square_a_landscape_and_a_portrait_format() -> None:
    sizes = {item.key: (item.width, item.height) for item in FORMATS}

    assert sizes == {"square": (1024, 1024), "landscape": (1216, 832), "portrait": (832, 1216)}
    assert DEFAULT_FORMAT == "square"


@pytest.mark.parametrize("item", FORMATS, ids=lambda item: item.key)
def test_every_format_is_a_valid_size_of_at_most_one_megapixel(item) -> None:  # type: ignore[no-untyped-def]
    for side in (item.width, item.height):
        assert side % SIDE_STEP == 0
        assert MIN_SIDE <= side <= MAX_SIDE
    assert item.width * item.height <= PIXELS_PER_MEGAPIXEL


def test_the_format_of_a_size_is_found_or_is_custom() -> None:
    assert format_of(1216, 832) == "landscape"
    assert format_of(832, 1216) == "portrait"
    assert format_of(1000, 1000) == CUSTOM


def test_the_size_of_a_format_is_known_and_custom_has_none() -> None:
    assert size_of("portrait") == (832, 1216)
    assert size_of(CUSTOM) is None
    assert size_of("something else") is None
