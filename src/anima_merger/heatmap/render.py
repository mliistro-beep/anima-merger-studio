"""A heat map as lines of text for a terminal (also for a future text interface).

Layout, wrapped to the width: a title, then for each group of blocks that fits the width a line
of block numbers (from 0, like the rest of the app) and one row per part; then the scale, the
reliability and the notes. Every block is one cell, `cell_width` characters wide and one space
apart.

Without colours a cell is the level as a character: `▁▂▃▄▅▆▇█` for a single measure (▁ is 0), and
for a comparison the side and the size (`A▂` .. `A█` more in the first, `B▂` .. `B█` more in the
second, `==` equal); `··` is a block with no value. With colours a cell is a coloured background
(truecolor or the 256-colour cube) and keeps the same character on it, in black or white text
whichever is readable, so a copy, a screenshot or a light terminal keeps the information. The
text is made safe first: a control character becomes
`<U+XXXX>`, so a name can never move the cursor or recolour the screen.
"""

import textwrap
import unicodedata
from collections.abc import Callable

from anima_merger.core.escape import FORBIDDEN_CATEGORIES
from anima_merger.heatmap.levels import DIVERGING_STEPS, LEVELS
from anima_merger.heatmap.model import Heatmap, Legend, Mode, ScaleKind
from anima_merger.heatmap.palette import (
    DIVERGING,
    DIVERGING_256,
    SEQUENTIAL,
    SEQUENTIAL_256,
    Rgb,
    text_is_dark,
)
from anima_merger.heatmap.terminal import DEFAULT_WIDTH, ColorMode

BARS = "▁▂▃▄▅▆▇█"
MISSING = "·"
EQUAL = "="
_RESET = "\x1b[0m"
_MIN_CELL = 2
_BLOCK_LABEL = "block"
_ALL_LABEL = "all"
_SIDE_BARS = BARS[1::2]  # ▂▄▆█: the four sizes of a comparison
_FORMAT_DIGITS = ".3g"

_ELLIPSIS = "…"
_LABEL_SHARE = 3  # a label takes at most this fraction of the width
_BLACK_256, _WHITE_256 = 16, 231
_BLACK_RGB, _WHITE_RGB = (0, 0, 0), (255, 255, 255)

type Paint = Callable[[Mode, int, str], str]


def plain(text: str) -> str:
    """`text` with the control and invisible characters shown as `<U+XXXX>`."""
    return "".join(
        f"<U+{ord(char):04X}>" if unicodedata.category(char) in FORBIDDEN_CATEGORIES else char
        for char in text
    )


def _rgb_of(mode: Mode, level: int) -> Rgb:
    return SEQUENTIAL[level] if mode is Mode.SINGLE else DIVERGING[level + DIVERGING_STEPS]


def _index_of(mode: Mode, level: int) -> int:
    table = SEQUENTIAL_256 if mode is Mode.SINGLE else DIVERGING_256
    return table[level if mode is Mode.SINGLE else level + DIVERGING_STEPS]


def _truecolor(mode: Mode, level: int, text: str) -> str:
    red, green, blue = _rgb_of(mode, level)
    ink = _BLACK_RGB if text_is_dark(_rgb_of(mode, level)) else _WHITE_RGB
    return f"\x1b[48;2;{red};{green};{blue}m\x1b[38;2;{ink[0]};{ink[1]};{ink[2]}m{text}{_RESET}"


def _ansi256(mode: Mode, level: int, text: str) -> str:
    ink = _BLACK_256 if text_is_dark(_rgb_of(mode, level)) else _WHITE_256
    return f"\x1b[48;5;{_index_of(mode, level)}m\x1b[38;5;{ink}m{text}{_RESET}"


def _paint(color: ColorMode) -> Paint | None:
    return {ColorMode.TRUECOLOR: _truecolor, ColorMode.ANSI256: _ansi256}.get(color)


def _plain_cell(mode: Mode, level: int, width: int) -> str:
    if mode is Mode.SINGLE:
        return BARS[level] * width
    if level == 0:
        return EQUAL * width
    return ("A" if level > 0 else "B") + _SIDE_BARS[abs(level) - 1] * (width - 1)


def _cell(mode: Mode, level: int | None, width: int, paint: Paint | None) -> str:
    if level is None:
        return MISSING * width
    text = _plain_cell(mode, level, width)
    return text if paint is None else paint(mode, level, text)


def _fit(label: str, cap: int) -> str:
    """`label` cut to `cap` characters, the last one an ellipsis when something was cut."""
    return label if len(label) <= cap else label[: cap - 1] + _ELLIPSIS


def _levels_in_order(mode: Mode) -> range:
    return range(LEVELS) if mode is Mode.SINGLE else range(-DIVERGING_STEPS, DIVERGING_STEPS + 1)


def _number(value: float) -> str:
    return format(value, _FORMAT_DIGITS)


def _wrapped(text: str, width: int) -> list[str]:
    return textwrap.wrap(plain(text), width=max(width, 1), subsequent_indent="  ") or [""]


def _swatches(legend: Legend, paint: Paint | None) -> str:
    """The steps of the scale as they appear in the map: coloured, or as characters."""
    levels = _levels_in_order(legend.mode)
    if paint is None and legend.mode is Mode.SINGLE:
        return BARS
    cells = [_cell(legend.mode, level, _MIN_CELL, paint) for level in levels]
    return ("" if legend.mode is Mode.SINGLE else " ").join(cells)


def _single_ends(legend: Legend) -> str:
    unit = f"({plain(legend.unit)})"
    if legend.scale is ScaleKind.FIXED:
        return f"fixed scale {_number(legend.minimum)} to {_number(legend.maximum)} {unit}"
    return f"{_number(legend.minimum)} to the largest value, {_number(legend.maximum)} {unit}"


def _comparison_ends(legend: Legend, paint: Paint | None) -> str:
    low_name, high_name = ("B", "A") if paint is None else ("blue", "orange")
    return (
        f"{low_name} = more in {legend.low_side} (down to {_number(legend.minimum)}), "
        f"{high_name} = more in {legend.high_side} (up to {_number(legend.maximum)}); "
        f"unit: {legend.unit}"
    )


def _scale_lines(legend: Legend, paint: Paint | None, width: int) -> list[str]:
    if not legend.has_data:
        return _wrapped("No value could be measured, so there is no scale.", width)
    ends = _single_ends(legend) if legend.mode is Mode.SINGLE else _comparison_ends(legend, paint)
    return [f"Scale: {_swatches(legend, paint)}", *_wrapped(f"  {ends}", width)]


def _status_lines(heatmap: Heatmap, legend: Legend, width: int) -> list[str]:
    lines: list[str] = []
    if heatmap.missing_blocks() or any(None in row.values for row in heatmap.rows):
        lines += _wrapped(f"{MISSING * 2} = no data (this was not measured for the block)", width)
    if legend.has_data and legend.all_zero:
        lines += _wrapped(
            "All the values are 0: every block is at the lowest level of the scale.", width
        )
    return lines


def _closing_lines(heatmap: Heatmap, width: int) -> list[str]:
    lines = _wrapped(
        f"Reliability of the numbers: {heatmap.reliability} (measured on the weights)", width
    )
    if heatmap.reading is not None:
        reading = heatmap.reading
        lines += _wrapped(f"Reading: {reading.text} (reliability: {reading.reliability})", width)
    for note in heatmap.notes:
        lines += _wrapped(f"Note: {note}", width)
    return lines


def render(
    heatmap: Heatmap, *, width: int = DEFAULT_WIDTH, color: ColorMode = ColorMode.NONE
) -> list[str]:
    """The lines of the map for a terminal `width` characters wide, with `color` colours."""
    paint = _paint(color)
    label_cap = max(width // _LABEL_SHARE, len(_BLOCK_LABEL))
    labels = [_fit(plain(row.part or _ALL_LABEL), label_cap) for row in heatmap.rows]
    label_width = max(len(_BLOCK_LABEL), *(len(label) for label in labels))
    cell_width = max(_MIN_CELL, len(str(heatmap.blocks - 1)))
    per_line = max(1, (width - label_width) // (cell_width + 1))
    levels = heatmap.levels()
    lines = _wrapped(f"{heatmap.title} ({heatmap.unit})", width)
    for start in range(0, heatmap.blocks, per_line):
        stop = min(start + per_line, heatmap.blocks)
        if start:
            lines.append("")
        lines.append(
            _BLOCK_LABEL.ljust(label_width)
            + "".join(f" {block:>{cell_width}}" for block in range(start, stop))
        )
        for label, row_levels in zip(labels, levels, strict=True):
            cells = (
                _cell(heatmap.mode, level, cell_width, paint) for level in row_levels[start:stop]
            )
            lines.append(label.ljust(label_width) + "".join(f" {cell}" for cell in cells))
    legend = heatmap.legend()
    lines += ["", *_scale_lines(legend, paint, width), *_status_lines(heatmap, legend, width)]
    return [*lines, *_closing_lines(heatmap, width)]
