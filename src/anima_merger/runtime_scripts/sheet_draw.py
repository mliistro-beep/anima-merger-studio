"""Draw the summary sheets of a grid with Pillow and write them as JPEG files.

Used by `make_sheet.py` (sheets only, no model) and by `generate_grid.py` (at the end of a run).
What goes where is decided by `preview/grid_sheet_layout.py` (tested without Pillow); this module
only draws that list: the header and the labels as text, each cell scaled into its box, and a
grey box that says "missing" (or "unreadable") for a cell that cannot be shown. Pillow is
imported when it is used, so the import of this module never needs it.

Each sheet is written as `NAME.jpg.partial` and given its name when complete (JPEG quality 90),
replacing only a sheet this app made before (`preview/grid_sheet_files.py`). The job is untrusted
(`preview/grid_sheet_job.py`), and the folder must hold a `grid.json`, so a wrong job cannot make
the script write into a folder that is not a grid.
"""

import io
import math
import os
import warnings
from pathlib import Path
from typing import Any

from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.grid_sheet_files import (
    MAX_CELL_BYTES,
    MAX_CELL_PIXELS,
    MAX_CELL_SIDE,
    SheetError,
    open_cell,
    open_partial,
    publish,
    with_mark,
)
from anima_merger.preview.grid_sheet_job import SheetJob, SheetSpec
from anima_merger.preview.grid_sheet_layout import (
    DiffCell,
    FrameOp,
    SheetPlan,
    TextOp,
    TileOp,
    plan_sheet,
)
from anima_merger.preview.script_run import EXIT_FAILED, EXIT_OK, Say, partial_path
from anima_merger.runtime_scripts.blocks_draw import write_blocks

JPEG_QUALITY = 90
FONT_SIZE = 16
LINE_HEIGHT = FONT_SIZE + 4
MAX_ERROR_CHARS = 600
GRID_FILE = "grid.json"
BACKGROUND = (255, 255, 255)
INK = (20, 20, 20)
GREY = (200, 200, 200)
_MISSING = "missing"
_UNREADABLE = "unreadable"
_PILLOW_MISSING = (
    "Pillow, which draws the sheet, is not installed in the runtime. Run 'anima-merger setup' "
    "to install what is missing, then run the command again"
)
_NOT_A_GRID = (
    "{folder} is not the folder of a grid (it holds no grid.json), so no sheet was written there"
)


def _font(font_module: Any) -> Any:
    try:
        return font_module.load_default(size=FONT_SIZE)
    except TypeError:  # an older Pillow: its own small font
        return font_module.load_default()


def _grey_box(draw: Any, op: TileOp, font: Any, word: str) -> None:
    draw.rectangle((op.x, op.y, op.x + op.width - 1, op.y + op.height - 1), fill=GREY)
    width = math.ceil(draw.textlength(word, font=font))
    draw.text(
        (op.x + (op.width - width) // 2, op.y + (op.height - LINE_HEIGHT) // 2),
        word,
        fill=INK,
        font=font,
    )


def _scaled(image_module: Any, handle: Any, op: TileOp) -> Any | str:
    with image_module.open(handle, formats=["PNG"]) as source:
        width, height = source.size
        if max(width, height) > MAX_CELL_SIDE or width * height > MAX_CELL_PIXELS:
            return _UNREADABLE
        source.load()
        return source.convert("RGB").resize((op.width, op.height), image_module.Resampling.LANCZOS)


def _tile(modules: Any, folder: Path, op: TileOp) -> Any | str:
    """The cell scaled into its box, or the word that says why it cannot be shown."""
    image_module = modules.Image
    with open_cell(folder / op.file, limit=MAX_CELL_BYTES) as handle:
        if handle is None:
            return _MISSING
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", image_module.DecompressionBombWarning)
                return _scaled(image_module, handle, op)
        except (
            OSError,
            ValueError,
            SyntaxError,
            image_module.DecompressionBombError,
            image_module.DecompressionBombWarning,
        ):
            return _UNREADABLE


def _draw(modules: Any, plan: SheetPlan, folder: Path, font: Any) -> Any:
    canvas = modules.Image.new("RGB", (plan.width, plan.height), BACKGROUND)
    draw = modules.ImageDraw.Draw(canvas)
    for op in plan.ops:
        if isinstance(op, TextOp):
            draw.text((op.x, op.y), op.text, fill=INK, font=font)
            continue
        if isinstance(op, FrameOp):
            draw.rectangle((op.x, op.y, op.x + op.width - 1, op.y + op.height - 1), outline=INK)
            continue
        tile = _tile(modules, folder, op)
        if isinstance(tile, str):
            _grey_box(draw, op, font, tile)
        else:
            canvas.paste(tile, (op.x, op.y))
    return canvas


def _jpeg(canvas: Any) -> bytes:
    buffer = io.BytesIO()
    canvas.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return with_mark(buffer.getvalue())


def _write(data: bytes, final: Path) -> None:
    """Write `data` as `final` through its partial file; nothing is left behind on failure."""
    partial = partial_path(final)
    handle = open_partial(final)  # a file that is not ours is refused here, and left alone
    try:
        with handle:
            handle.write(data)
        publish(partial, final)
    except BaseException:
        if os.path.lexists(partial):
            os.unlink(partial)
        raise


def _modules() -> Any:
    from PIL import (  # type: ignore[import-not-found]
        Image,
        ImageDraw,
        ImageFont,
        PngImagePlugin,
    )

    Image.MAX_IMAGE_PIXELS = MAX_CELL_PIXELS  # Pillow refuses (and warns) above this
    return type(
        "Modules",
        (),
        {
            "Image": Image,
            "ImageDraw": ImageDraw,
            "ImageFont": ImageFont,
            "PngImagePlugin": PngImagePlugin,
        },
    )


def _write_sheet(
    modules: Any, job: SheetJob, sheet: SheetSpec, font: Any, diffs: tuple[DiffCell, ...]
) -> Path:
    final = job.folder / sheet.file_name
    measuring = modules.ImageDraw.Draw(modules.Image.new("RGB", (1, 1), BACKGROUND))
    plan = plan_sheet(
        sheet,
        (job.tile_width, job.tile_height),
        lambda text: math.ceil(measuring.textlength(text, font=font)),
        LINE_HEIGHT,
        diffs,
    )
    _write(_jpeg(_draw(modules, plan, job.folder, font)), final)
    return final


def write_sheets(job: SheetJob, say: Say) -> None:
    """Build every sheet of `job` and say `SHEET: path` after each; SheetError, OSError or
    ImportError when one cannot be made (the sheets before it stay). A `blocks` job is scored
    first (`blocks_draw.py`): its difference images and table are written, then the sheets show
    them; ScoreError and BlocksFileError stop it before any sheet."""
    if not os.path.lexists(job.folder / GRID_FILE):
        raise SheetError(_NOT_A_GRID.format(folder=job.folder))
    modules = _modules()
    font = _font(modules.ImageFont)
    diffs = write_blocks(modules, job, say)
    for sheet in job.sheets:
        say("SHEET", str(_write_sheet(modules, job, sheet, font, diffs)))


def build_sheets(job: SheetJob, say: Say) -> int:
    """The exit code of building the sheets: 0, or 1 with an `ERROR` line that says what to do."""
    try:
        write_sheets(job, say)
    except ImportError:
        say("ERROR", _PILLOW_MISSING)
    except (AnimaMergerError, OSError) as error:
        say("ERROR", " ".join(str(error).split())[:MAX_ERROR_CHARS])
    else:
        return EXIT_OK
    return EXIT_FAILED
