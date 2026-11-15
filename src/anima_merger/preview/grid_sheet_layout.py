"""Where everything goes on a sheet: the header lines, the labels over the columns and beside the
rows, and the boxes of the cells, as a list of things to draw. Pure arithmetic: the width of a
text is given by the caller (the script measures it with its font), so it is tested without
Pillow.
"""

from collections.abc import Callable
from dataclasses import dataclass

from anima_merger.preview.grid_sheet import fit_text
from anima_merger.preview.grid_sheet_job import SheetSpec

MARGIN = 16
GAP = 8  # between two cells
PAD = 8  # between a label and the cells
HEADER_SPACING = 4  # extra space under a header line
MAX_ROW_LABEL_WIDTH = 240
MIN_LABEL_CHARS = (
    5  # a column label keeps at least this many characters (a short text and then the ellipsis)
)
MIN_WIDTH = 640  # a header line needs some room even over one narrow cell


@dataclass(frozen=True)
class TextOp:
    x: int
    y: int
    text: str


@dataclass(frozen=True)
class TileOp:
    """A cell: the file of its image and the box it is drawn in."""

    x: int
    y: int
    width: int
    height: int
    file: str


@dataclass(frozen=True)
class SheetPlan:
    width: int
    height: int
    ops: tuple[TextOp | TileOp, ...]


def _row_label_width(sheet: SheetSpec, measure: Callable[[str], int]) -> int:
    widest = max(measure(text) for text in sheet.rows)
    return 0 if not widest else min(widest, MAX_ROW_LABEL_WIDTH) + PAD


def _column_width(tile_w: int, measure: Callable[[str], int]) -> int:
    """The room of a column: the cell, or the least that keeps its label readable when the cell
    is very narrow (a very tall image)."""
    return max(tile_w, measure("W" * MIN_LABEL_CHARS))


def plan_sheet(
    sheet: SheetSpec, tile: tuple[int, int], measure: Callable[[str], int], line_height: int
) -> SheetPlan:
    """The things to draw for `sheet` with cells of size `tile`, for a font whose texts are
    measured by `measure` and whose lines are `line_height` pixels high."""
    tile_w, tile_h = tile
    header_h = len(sheet.header) * (line_height + HEADER_SPACING)
    left = _row_label_width(sheet, measure)
    x0 = MARGIN + left
    top = MARGIN + header_h
    y0 = top + line_height + PAD
    columns, rows = len(sheet.columns), len(sheet.rows)
    slot = _column_width(tile_w, measure)
    width = max(MIN_WIDTH, x0 + columns * slot + (columns - 1) * GAP + MARGIN)
    height = y0 + rows * tile_h + (rows - 1) * GAP + MARGIN
    ops: list[TextOp | TileOp] = [
        TextOp(
            MARGIN,
            MARGIN + n * (line_height + HEADER_SPACING),
            fit_text(text, width - 2 * MARGIN, measure),
        )
        for n, text in enumerate(sheet.header)
    ]
    ops += [
        TextOp(x0 + c * (slot + GAP), top, fit_text(text, slot, measure))
        for c, text in enumerate(sheet.columns)
    ]
    ops += [
        TextOp(
            MARGIN,
            y0 + r * (tile_h + GAP) + max(0, (tile_h - line_height) // 2),
            fit_text(text, left - PAD, measure),
        )
        for r, text in enumerate(sheet.rows)
        if text
    ]
    ops += [
        TileOp(x0 + t.column * (slot + GAP), y0 + t.row * (tile_h + GAP), tile_w, tile_h, t.file)
        for t in sheet.tiles
    ]
    return SheetPlan(width, height, tuple(ops))
