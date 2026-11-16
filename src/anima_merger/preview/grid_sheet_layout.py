"""Where everything goes on a sheet: the header lines, the labels over the columns and beside the
rows, and the boxes of the cells, as a list of things to draw. Pure arithmetic: the width of a
text is given by the caller (the script measures it with its font), so it is tested without
Pillow.

A sheet with one row and no row label (no y axis) wraps at `MAX_COLUMNS` columns into bands, each
with the labels over its cells (this holds for `grid` as for `blocks`: any grid with only an x
axis). For `blocks` each cell may also have a difference image, framed, and captions under it
(`DiffCell`), inside its band.
"""

from collections.abc import Callable, Sequence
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
MAX_COLUMNS = 4  # a row of more cells is wrapped
BAND_GAP = 2 * GAP  # between two bands of a wrapped row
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
class FrameOp:
    """A 1 pixel line around the box (`x`, `y`, `width`, `height`): the frame of a difference
    image, so that one that is all white (a large difference) still shows where it ends."""

    x: int
    y: int
    width: int
    height: int


@dataclass(frozen=True)
class DiffCell:
    """What goes under the cell `cell` (a file of the sheet): the difference image `file` (None
    when there is none, as for the reference) and the lines of `captions`."""

    cell: str
    file: str | None
    captions: tuple[str, ...]


@dataclass(frozen=True)
class SheetPlan:
    width: int
    height: int
    ops: tuple[TextOp | TileOp | FrameOp, ...]


def _row_label_width(sheet: SheetSpec, measure: Callable[[str], int]) -> int:
    widest = max(measure(text) for text in sheet.rows)
    return 0 if not widest else min(widest, MAX_ROW_LABEL_WIDTH) + PAD


def _column_width(tile_w: int, measure: Callable[[str], int]) -> int:
    """The room of a column: the cell, or the least that keeps its label readable when the cell
    is very narrow (a very tall image)."""
    return max(tile_w, measure("W" * MIN_LABEL_CHARS))


def _header_ops(
    sheet: SheetSpec, width: int, measure: Callable[[str], int], line_height: int
) -> list[TextOp | TileOp | FrameOp]:
    return [
        TextOp(
            MARGIN,
            MARGIN + n * (line_height + HEADER_SPACING),
            fit_text(text, width - 2 * MARGIN, measure),
        )
        for n, text in enumerate(sheet.header)
    ]


def _plan_bands(
    sheet: SheetSpec,
    tile: tuple[int, int],
    measure: Callable[[str], int],
    line_height: int,
    diffs: Sequence[DiffCell],
) -> SheetPlan:
    """One row of cells, wrapped at `MAX_COLUMNS`: each band is its labels, its cells and, with
    `diffs`, the difference images and captions under the cells."""
    tile_w, tile_h = tile
    slot = _column_width(tile_w, measure)
    columns = len(sheet.columns)
    per_band = min(columns, MAX_COLUMNS)
    bands = -(-columns // per_band)
    caption_h = max((len(d.captions) for d in diffs), default=0) * line_height
    diff_h = GAP + tile_h + caption_h if diffs else 0
    band_h = line_height + PAD + tile_h + diff_h
    top = MARGIN + len(sheet.header) * (line_height + HEADER_SPACING)
    width = max(MIN_WIDTH, MARGIN + per_band * slot + (per_band - 1) * GAP + MARGIN)
    ops = _header_ops(sheet, width, measure, line_height)

    def place(column: int) -> tuple[int, int]:  # the x of the column and the top of its band
        return (
            MARGIN + (column % per_band) * (slot + GAP),
            top + (column // per_band) * (band_h + BAND_GAP),
        )

    ops += [
        TextOp(*place(c), fit_text(text, slot, measure)) for c, text in enumerate(sheet.columns)
    ]
    ops += [
        TileOp(place(t.column)[0], place(t.column)[1] + line_height + PAD, tile_w, tile_h, t.file)
        for t in sheet.tiles
    ]
    columns_of = {t.file: t.column for t in sheet.tiles}
    for diff in diffs:
        if diff.cell not in columns_of:
            continue
        x, band_top = place(columns_of[diff.cell])
        y = band_top + line_height + PAD + tile_h + GAP
        if diff.file is not None:
            ops.append(FrameOp(x - 1, y - 1, tile_w + 2, tile_h + 2))
            ops.append(TileOp(x, y, tile_w, tile_h, diff.file))
        ops += [
            TextOp(x, y + tile_h + n * line_height, fit_text(text, slot, measure))
            for n, text in enumerate(diff.captions)
        ]
    height = top + bands * band_h + (bands - 1) * BAND_GAP + MARGIN
    return SheetPlan(width, height, tuple(ops))


def plan_sheet(
    sheet: SheetSpec,
    tile: tuple[int, int],
    measure: Callable[[str], int],
    line_height: int,
    diffs: Sequence[DiffCell] = (),
) -> SheetPlan:
    """The things to draw for `sheet` with cells of size `tile`, for a font whose texts are
    measured by `measure` and whose lines are `line_height` pixels high. `diffs` (the sheet of
    `blocks`) go under their cells; they are drawn only on a sheet without row labels."""
    if len(sheet.rows) == 1 and not sheet.rows[0]:
        return _plan_bands(sheet, tile, measure, line_height, diffs)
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
    ops = _header_ops(sheet, width, measure, line_height)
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
