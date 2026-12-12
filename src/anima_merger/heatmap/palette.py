"""The colours of the maps, chosen to be read by people who do not tell red from green.

Sequential (one measure): a viridis-like ramp from dark purple to yellow. It gets lighter at
every step, so it also reads as a grey ramp. Diverging (two things compared): blue for the second
side, orange for the first, a light neutral in the middle; blue and orange stay apart for the
common kinds of colour blindness. Red and green are never the two ends of a scale.
"""

from typing import Final

type Rgb = tuple[int, int, int]

SEQUENTIAL: Final[tuple[Rgb, ...]] = (
    (68, 1, 84),
    (70, 50, 126),
    (54, 92, 141),
    (39, 127, 142),
    (31, 161, 135),
    (74, 193, 109),
    (160, 218, 57),
    (253, 231, 37),
)
# From "most in the second side" (level -4) to "most in the first" (level +4).
DIVERGING: Final[tuple[Rgb, ...]] = (
    (33, 102, 172),
    (67, 147, 195),
    (146, 197, 222),
    (209, 229, 240),
    (247, 247, 247),
    (254, 224, 182),
    (253, 184, 99),
    (224, 130, 20),
    (179, 88, 6),
)
# The same ramps for a 256-colour terminal, picked by hand from the colour cube (indices 16 to
# 231, the grey ramp is not used): every index is different, the sequential one gets lighter at
# every step, the diverging one is blue to orange with the lightest colour in the middle. Rounding
# the RGB values to the cube would merge neighbouring levels.
SEQUENTIAL_256: Final[tuple[int, ...]] = (53, 55, 24, 30, 36, 71, 149, 220)
DIVERGING_256: Final[tuple[int, ...]] = (25, 67, 110, 189, 231, 223, 215, 172, 130)
_RED_WEIGHT, _GREEN_WEIGHT, _BLUE_WEIGHT = 0.2126, 0.7152, 0.0722
_DARK_TEXT_ABOVE = 128.0  # a background lighter than this gets black text, else white


def luminance(rgb: Rgb) -> float:
    """The brightness of a colour, 0 to 255 (the weights of the sRGB primaries)."""
    red, green, blue = rgb
    return _RED_WEIGHT * red + _GREEN_WEIGHT * green + _BLUE_WEIGHT * blue


def text_is_dark(background: Rgb) -> bool:
    """True when black text is the readable one on `background`, false when white is."""
    return luminance(background) > _DARK_TEXT_ABOVE
