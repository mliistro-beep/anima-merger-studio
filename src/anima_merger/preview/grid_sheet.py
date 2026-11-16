"""The summary sheet of a grid, as data (no Pillow, no files): the names, the labels, the header
and the cells of each sheet, and the shortening of a text that is too long.

The x values go across the columns and the y values down the rows. With a z axis there is one
sheet for each z value. The data is a `SheetJob` (`grid_sheet_job.py`); the script draws it
(`runtime_scripts/sheet_draw.py`) with the placing of `grid_sheet_layout.py`.
"""

from collections.abc import Callable, Sequence
from pathlib import Path

from anima_merger.core.escape import is_plain
from anima_merger.preview.grid_axes import LABEL_AXES, Axis
from anima_merger.preview.grid_cells import Cell, index_digits
from anima_merger.preview.grid_sheet_job import (
    MAX_TEXT_CHARS,
    TILE_SIDE,
    BlocksSpec,
    SheetJob,
    SheetSpec,
    SheetTile,
)
from anima_merger.preview.request import GenerationRequest

SHEET_NAME = "sheet"
SHEET_SUFFIX = ".jpg"
ELLIPSIS = "..."
_AXES_OF_THE_HEADER = ("seed", "steps", "cfg", "sampler")


def clean(text: str) -> str:
    """`text` with each control, invisible or separator character shown as `?`."""
    return "".join(char if is_plain(char) else "?" for char in text)


def shorten(text: str, limit: int) -> str:
    """`text` as it is when it has at most `limit` characters, else cut to `limit` characters
    ending in an ellipsis (`...`)."""
    if len(text) <= limit:
        return text
    if limit <= len(ELLIPSIS):
        return ELLIPSIS[: max(limit, 0)]
    return text[: limit - len(ELLIPSIS)] + ELLIPSIS


def fit_text(text: str, max_width: int, measure: Callable[[str], int]) -> str:
    """The longest of `text` (shortened with an ellipsis) whose `measure` is at most `max_width`;
    an empty text when not even the ellipsis fits."""
    for limit in range(len(text), 0, -1):
        shown = shorten(text, limit)
        if measure(shown) <= max_width:
            return shown
    return ""


def axis_label(axis: Axis, value: str) -> str:
    """`name = value` for one value of an axis (a model shows its file name only; the axes of
    `blocks` and of the scale show the value, which is already the label of its cell)."""
    if axis.name in LABEL_AXES:
        return shorten(clean(value), MAX_TEXT_CHARS)
    shown = Path(value).name if axis.name == "model" else value
    return shorten(clean(f"{axis.name} = {shown}"), MAX_TEXT_CHARS)


def sheet_names(axes: Sequence[Axis]) -> tuple[str, ...]:
    """The file names of the sheets: one `sheet.jpg`, or `sheet_zNN.jpg` for each z value
    (padded like the names of the cells)."""
    if len(axes) < len(("x", "y", "z")):
        return (SHEET_NAME + SHEET_SUFFIX,)
    digits = index_digits(axes)
    return tuple(
        f"{SHEET_NAME}_z{position:0{digits}d}{SHEET_SUFFIX}"
        for position in range(1, len(axes[2].values) + 1)
    )


def _model_part(request: GenerationRequest) -> str:
    if request.merge is None:
        return f"model: {request.checkpoint.name}"
    return "merge: " + " + ".join(path.name for path in request.merge.sources)


def header_line(request: GenerationRequest, axes: Sequence[Axis]) -> str:
    """The base values of the grid that are not on an axis, as one line."""
    on_axes = {axis.name for axis in axes}
    parts = {
        "model": _model_part(request),
        "seed": f"seed {request.seed}",
        "steps": f"steps {request.steps}",
        "cfg": f"cfg {request.cfg:g}",
        "sampler": f"sampler {request.sampler}",
    }
    shown = [text for name, text in parts.items() if name not in on_axes]
    shown.append(f"{request.width}x{request.height}")
    return shorten(clean(", ".join(shown)), MAX_TEXT_CHARS)


def tile_size(request: GenerationRequest) -> tuple[int, int]:
    """The size of a cell on the sheet: `TILE_SIDE` pixels on its longer side."""
    longer = max(request.width, request.height)
    return (
        max(1, round(request.width * TILE_SIDE / longer)),
        max(1, round(request.height * TILE_SIDE / longer)),
    )


def _position(axis: Axis, cell: Cell) -> int:
    return axis.values.index(dict(cell.values)[axis.name])


def _spec(
    name: str, header: tuple[str, ...], axes: Sequence[Axis], cells: Sequence[Cell]
) -> SheetSpec:
    x = axes[0]
    y = axes[1] if len(axes) > 1 else None
    return SheetSpec(
        file_name=name,
        header=header,
        columns=tuple(axis_label(x, value) for value in x.values),
        rows=("",) if y is None else tuple(axis_label(y, value) for value in y.values),
        tiles=tuple(
            SheetTile(
                file=cell.file_name,
                column=_position(x, cell),
                row=0 if y is None else _position(y, cell),
            )
            for cell in cells
        ),
    )


def sheet_job_of(
    request: GenerationRequest,
    axes: Sequence[Axis],
    cells: Sequence[Cell],
    folder: Path,
    blocks: BlocksSpec | None = None,
) -> SheetJob:
    """The sheets of the grid whose cells are `cells`, to build in `folder`; `blocks` (the cells
    of a `blocks` run) makes the script score them first."""
    names = sheet_names(axes)
    base = header_line(request, axes)
    sheets: tuple[SheetSpec, ...]
    if len(axes) < len(("x", "y", "z")):
        sheets = (_spec(names[0], (base,), axes, cells),)
    else:
        z = axes[2]
        sheets = tuple(
            _spec(
                name,
                (base, axis_label(z, value)),
                axes,
                [cell for cell in cells if dict(cell.values)[z.name] == value],
            )
            for name, value in zip(names, z.values, strict=True)
        )
    width, height = tile_size(request)
    return SheetJob(
        folder=folder, tile_width=width, tile_height=height, sheets=sheets, blocks=blocks
    )
