"""What a window needs to draw a heat map by hand: the grid geometry, the colour of a level, the
text of a tooltip and the lines of the legend. No Qt: the widget only paints what is worked out
here, so it is tested without a window.
"""

import html
import math
from dataclasses import dataclass
from typing import Final

from anima_merger.heatmap.build_common import ALL_PART
from anima_merger.heatmap.levels import DIVERGING_STEPS
from anima_merger.heatmap.model import Heatmap, Legend, Mode, ScaleKind
from anima_merger.heatmap.palette import DIVERGING, SEQUENTIAL, Rgb
from anima_merger.heatmap.render import MISSING, plain
from anima_merger.i18n import t

MAX_CELL_HEIGHT: Final = 40
_TOOLTIP_DIGITS = ".6g"
_LEGEND_DIGITS = ".3g"
type Rect = tuple[float, float, float, float]


@dataclass(frozen=True)
class GridLayout:
    """The grid: blocks as columns, parts as rows, from `left` and `top` in pixels."""

    columns: int
    rows: int
    left: float
    top: float
    cell_width: float
    cell_height: float


def grid_layout(
    heatmap: Heatmap, width: float, height: float, *, label_width: float, header_height: float
) -> GridLayout:
    """The grid that fits a `width` x `height` area after the labels of the rows and the
    header with the block numbers; a cell is never smaller than a pixel."""
    rows = len(heatmap.rows)
    cell_width = max(1.0, (width - label_width) / heatmap.blocks)
    cell_height = min(float(MAX_CELL_HEIGHT), max(1.0, (height - header_height) / rows))
    return GridLayout(heatmap.blocks, rows, label_width, header_height, cell_width, cell_height)


def cell_rect(layout: GridLayout, row: int, block: int) -> Rect:
    """The rectangle (x, y, width, height) of a cell."""
    return (
        layout.left + block * layout.cell_width,
        layout.top + row * layout.cell_height,
        layout.cell_width,
        layout.cell_height,
    )


PixelRect = tuple[int, int, int, int]
_MIN_WIDTH_FOR_BORDER = 4  # a narrower cell is all colour: a border would eat most of it


def cell_pixels(layout: GridLayout, row: int, block: int) -> PixelRect:
    """The cell on whole pixels (x, y, width, height). Both edges are rounded, so each cell ends
    exactly where the next one starts: no hole and no overlap from the fractional width."""
    x, y, width, height = cell_rect(layout, row, block)
    left, top = round(x), round(y)
    return (left, top, round(x + width) - left, round(y + height) - top)


def cell_fill(layout: GridLayout, row: int, block: int) -> PixelRect:
    """The coloured part of a cell: one pixel less on the right and the bottom, so a thin line of
    the background marks where each block ends, unless the cell is too narrow for it."""
    x, y, width, height = cell_pixels(layout, row, block)
    if width < _MIN_WIDTH_FOR_BORDER:
        return (x, y, width, height)
    return (x, y, width - 1, max(1, height - 1))


def number_box(layout: GridLayout, block: int, *, text_width: int) -> tuple[float, int]:
    """Where the number of `block` goes (x and width): centred on its cell, even when it is
    wider than the cell."""
    x, _, width, _ = cell_rect(layout, 0, block)
    return (x + width / 2 - text_width / 2, text_width)


def cell_at(layout: GridLayout, x: float, y: float) -> tuple[int, int] | None:
    """The (row, block) of the cell at a point, None outside the grid."""
    column = math.floor((x - layout.left) / layout.cell_width)
    row = math.floor((y - layout.top) / layout.cell_height)
    if x < layout.left or y < layout.top or not (0 <= column < layout.columns):
        return None
    if not 0 <= row < layout.rows:
        return None
    return row, column


def number_step(cell_width: float, label_width: float) -> int:
    """Every how many blocks a number is written so that the numbers do not touch."""
    return max(1, math.ceil(label_width / cell_width))


def cell_color(mode: Mode, level: int) -> Rgb:
    """The colour of a display level (see `levels.py`) in the palette of the mode."""
    return SEQUENTIAL[level] if mode is Mode.SINGLE else DIVERGING[level + DIVERGING_STEPS]


def _part(heatmap: Heatmap, row: int) -> str:
    part = heatmap.rows[row].part
    return t("all") if part is None or part == ALL_PART else plain(part)


def tooltip_text(heatmap: Heatmap, row: int, block: int) -> str:
    """Block, part, exact value and unit of a cell; 'no data' for a block with no value.

    The names are HTML-escaped: Qt shows a tooltip as rich text when it looks like it, so a part
    named `<b>x</b>` must reach the screen as typed (the widget shows it as rich text).
    """
    part = html.escape(_part(heatmap, row))
    value = heatmap.rows[row].values[block]
    if value is None:
        return t(
            "Block {block}, {part}: no data (this was not measured for the block)",
            block=block,
            part=part,
        )
    number = format(value, _TOOLTIP_DIGITS)
    unit = html.escape(plain(heatmap.unit))
    if heatmap.mode is Mode.SINGLE:
        return t(
            "Block {block}, {part}: {value} ({unit})",
            block=block,
            part=part,
            value=number,
            unit=unit,
        )
    if value == 0:
        return t(
            "Block {block}, {part}: {value} ({unit}), equal",
            block=block,
            part=part,
            value=number,
            unit=unit,
        )
    side = html.escape(plain(heatmap.label_a if value > 0 else heatmap.label_b))
    return t(
        "Block {block}, {part}: {value} ({unit}), more in {side}",
        block=block,
        part=part,
        value=number,
        unit=unit,
        side=side,
    )


def tooltip_html(escaped: str) -> str:
    """The tooltip as rich text (a paragraph), so that its escapes are read back as typed."""
    return f"<p style='white-space:pre-wrap'>{escaped}</p>"


def swatch_rects(
    *, count: int, left: int, top: int, width: int, size: int, gap: int
) -> tuple[tuple[int, int, int, int], ...]:
    """The legend swatches (x, y, width, height) in a row of `width` pixels from `left`: of
    `size` when they fit, else narrower, never beyond the right edge; none when there is less
    than a pixel each."""
    if count <= 0 or width < count:  # no swatches rather than a broken row
        return ()
    step = min(size + gap, max(1, width // count))
    swatch = max(1, min(size, step - gap if step > gap else step))
    return tuple((left + index * step, top, swatch, size) for index in range(count))


@dataclass(frozen=True)
class VerticalPlan:
    """How the height is shared: the grid's height, and whether the legend is drawn."""

    grid_height: int
    show_legend: bool


MIN_CELL_FOR_LEGEND: Final = 8  # rows thinner than this are not worth a legend that squeezes them


def plan_vertical(
    *,
    height: int,
    grid_top: int,
    legend_height: int,
    rows: int,
    header_height: int,
    margin: int,
    gap: int,
    swatch: int = 14,
) -> VerticalPlan:
    """Share `height` between the grid and the legend (swatches and text under the grid).

    The legend is drawn only when the grid keeps at least `MIN_CELL_FOR_LEGEND` pixels a row
    after it; otherwise the grid takes all the height and the legend is left out, so that the
    two never overlap."""
    below = gap + swatch + gap + legend_height + margin
    with_legend = height - grid_top - below
    if with_legend - header_height >= rows * MIN_CELL_FOR_LEGEND:
        return VerticalPlan(with_legend, True)
    return VerticalPlan(max(1, height - grid_top - margin), False)


def _scale_line(heatmap: Heatmap, legend: Legend) -> str:
    unit = plain(legend.unit)
    low, high = format(legend.minimum, _LEGEND_DIGITS), format(legend.maximum, _LEGEND_DIGITS)
    if legend.mode is Mode.COMPARISON:
        return t(
            "Colours: blue = more in {low_side} (down to {low}), orange = more in {high_side} "
            "(up to {high}); unit: {unit}",
            low_side=plain(legend.low_side or ""),
            low=low,
            high_side=plain(legend.high_side or ""),
            high=high,
            unit=unit,
        )
    if legend.scale is ScaleKind.FIXED:
        return t("Fixed scale: {low} to {high} ({unit})", low=low, high=high, unit=unit)
    return t(
        "Open scale: from {low} to the largest value, {high} ({unit})",
        low=low,
        high=high,
        unit=unit,
    )


def legend_lines(heatmap: Heatmap) -> tuple[str, ...]:
    """The sentences under the map: scale kind, no data, reliability, reading and notes."""
    legend = heatmap.legend()
    lines = [
        _scale_line(heatmap, legend)
        if legend.has_data
        else t("No value could be measured, so there is no scale.")
    ]
    if any(None in row.values for row in heatmap.rows):
        lines.append(t("{mark} = no data (this was not measured for the block)", mark=MISSING * 2))
    if legend.has_data and legend.all_zero:
        lines.append(t("All the values are 0: every block is at the lowest level of the scale."))
    lines.append(
        t(
            "Reliability of the numbers: {reliability} (measured on the weights)",
            reliability=heatmap.reliability,
        )
    )
    if heatmap.reading is not None:
        reading = heatmap.reading
        lines.append(
            t(
                "Reading: {text} (reliability: {reliability})",
                text=plain(reading.text),
                reliability=reading.reliability,
            )
        )
    lines.extend(t("Note: {note}", note=plain(note)) for note in heatmap.notes)
    return tuple(lines)
