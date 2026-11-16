"""The Pillow part of `blocks`: read the cells, score them (`preview/blocks_scores.py`), write the
difference images and `blocks.csv`, and give back what the sheet shows under each cell.

Used by `sheet_draw.py` before it draws the sheet of a `blocks` run, in the sheet script
(`make_sheet.py`) and at the end of the run of the cells. It says `DIFF: path` for each
difference image, `CSV: path` for the table and `SCORE: cell mean changed share` for each cell.
The cells are read as untrusted files: a regular file of a bounded size, PNG only, bounded
pixels, never a global filter on Pillow's warnings. A difference image is a grey PNG that
carries a text chunk with `DIFF_MARK`, so that only a file this app made is replaced
(`preview/blocks_files.py`).
"""

import io
import warnings
from pathlib import Path
from typing import Any

from anima_merger.core.messages import message
from anima_merger.preview.blocks_files import (
    CSV_FILE,
    CSV_KIND,
    DIFF_KIND,
    DIFF_MARK,
    write_file,
)
from anima_merger.preview.blocks_scores import (
    RgbImage,
    ScoreError,
    analyse_cells,
    csv_text,
    diff_cells,
    score_line,
)
from anima_merger.preview.grid_sheet_files import (
    MAX_CELL_BYTES,
    MAX_CELL_PIXELS,
    MAX_CELL_SIDE,
    open_cell,
)
from anima_merger.preview.grid_sheet_job import SheetJob
from anima_merger.preview.grid_sheet_layout import DiffCell
from anima_merger.preview.script_run import Say

_MARK_KEY = "Software"
_MISSING = "it is not there (or it is not a plain file)"
_UNREADABLE = "it cannot be read as a PNG image of a size that this app makes"
_TOO_BIG_FOR_MEMORY = "there is not enough memory to read it"
_SMALLER = "Close other programs, or use a smaller width and height for the cells, then run again"
_AGAIN = "Run the same command again to make the cell, then the analysis is built from it"


def _pixels(image_module: Any, handle: Any) -> RgbImage | None:
    """The RGB pixels of the PNG in `handle`, or None when it is too large."""
    with image_module.open(handle, formats=["PNG"]) as source:
        width, height = source.size
        if max(width, height) > MAX_CELL_SIDE or width * height > MAX_CELL_PIXELS:
            return None
        source.load()
        return RgbImage(width, height, source.convert("RGB").tobytes())


def _read(modules: Any, folder: Path, name: str) -> RgbImage:
    """The cell `name` as pixels; ScoreError (what is wrong, what to do) when it cannot be."""
    image_module = modules.Image
    path = folder / name
    with open_cell(path, limit=MAX_CELL_BYTES) as handle:
        if handle is None:
            raise ScoreError(message(path, _MISSING, _AGAIN))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", image_module.DecompressionBombWarning)
                image = _pixels(image_module, handle)
        except MemoryError:
            raise ScoreError(message(path, _TOO_BIG_FOR_MEMORY, _SMALLER)) from None
        except (
            OSError,
            ValueError,
            SyntaxError,
            image_module.DecompressionBombError,
            image_module.DecompressionBombWarning,
        ):
            image = None
    if image is None:
        raise ScoreError(message(path, _UNREADABLE, _AGAIN))
    return image


def _png(modules: Any, size: tuple[int, int], grey: bytes) -> bytes:
    info = modules.PngImagePlugin.PngInfo()
    info.add_text(_MARK_KEY, DIFF_MARK.decode("ascii"))
    buffer = io.BytesIO()
    modules.Image.frombytes("L", size, grey).save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def write_blocks(modules: Any, job: SheetJob, say: Say) -> tuple[DiffCell, ...]:
    """Score the cells of `job.blocks` against the reference and write `diff_NN.png` for each
    cell but the reference, then `blocks.csv`; returns what the sheet shows under each cell.
    ScoreError or BlocksFileError (the files already written stay)."""
    spec = job.blocks
    if spec is None:
        return ()

    def save_diff(name: str, size: tuple[int, int], grey: bytes) -> None:
        path = job.folder / name
        write_file(path, _png(modules, size, grey), DIFF_KIND)
        say("DIFF", str(path))

    scores = analyse_cells(spec, lambda name: _read(modules, job.folder, name), save_diff)
    table = job.folder / CSV_FILE
    write_file(table, csv_text(scores).encode("utf-8"), CSV_KIND)
    say("CSV", str(table))
    for score in scores:
        say("SCORE", score_line(score))
    return diff_cells(scores)
