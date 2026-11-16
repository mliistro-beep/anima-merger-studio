"""What the script is given to build the summary sheet(s) of a grid: where each cell goes and what
is written around it (`grid_sheet.py` makes it, `runtime_scripts/sheet_draw.py` draws it).

The script reads it as untrusted data: every name is a plain file name of the grid folder (a cell
or a sheet, never a path), the texts hold no control or invisible character and are bounded, and
the counts are bounded, so a wrong file cannot make it open another file or draw a huge image.
The job travels in the job file of the run (`GridJob.sheets`) or, to build the sheets of a
finished grid without loading any model, in a file of its own (`create_sheet_job_file`).
"""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from anima_merger.core.escape import is_plain
from anima_merger.core.io import short_text
from anima_merger.core.messages import message
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.preview.merge_job import (
    GRID_JOB_PREFIX,
    MergeJobError,
    create_job_file,
    read_job_bytes,
)
from anima_merger.runtime.settings import AbsolutePath

TILE_SIDE = 512  # the longer side of a cell on the sheet, in pixels
MAX_TEXT_CHARS = 300
MAX_HEADER_LINES = 3
MAX_SHEET_JOB_BYTES = 1024 * 1024
_SHEET_NAME = re.compile(r"sheet(_z[0-9]{2,3})?\.jpg")
_TILE_NAME = re.compile(r"cell_[0-9]{2,3}(-[0-9]{2,3}){0,2}\.png")
_BLOCKS_CELL_NAME = re.compile(r"cell_[0-9]{2,3}\.png")
_NOUN = "sheet request"
_MAX_SHOWN_PROBLEMS = 3


def _plain(value: str) -> str:
    if len(value) > MAX_TEXT_CHARS or not is_plain(value):
        raise ValueError("a text of a sheet is too long or holds a control character")
    return value


class SheetTile(BaseModel):
    """One cell on a sheet: its file in the grid folder and its place (from 0)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    file: str
    column: int = Field(ge=0, lt=MAX_CELLS)
    row: int = Field(ge=0, lt=MAX_CELLS)

    @field_validator("file")
    @classmethod
    def _cell_name(cls, value: str) -> str:
        if not _TILE_NAME.fullmatch(value):
            raise ValueError("a cell of a sheet is a cell_*.png file of the grid folder")
        return value


class SheetSpec(BaseModel):
    """One sheet: its file, the header lines, the labels across (one per column) and down (one
    per row, empty strings when there is no y axis) and the cells."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    file_name: str
    header: tuple[str, ...] = Field(max_length=MAX_HEADER_LINES)
    columns: tuple[str, ...] = Field(min_length=1, max_length=MAX_CELLS)
    rows: tuple[str, ...] = Field(min_length=1, max_length=MAX_CELLS)
    tiles: tuple[SheetTile, ...] = Field(min_length=1, max_length=MAX_CELLS)

    @field_validator("file_name")
    @classmethod
    def _sheet_name(cls, value: str) -> str:
        if not _SHEET_NAME.fullmatch(value):
            raise ValueError("a sheet is named sheet.jpg or sheet_zNN.jpg")
        return value

    @field_validator("header", "columns", "rows")
    @classmethod
    def _texts(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for text in value:
            _plain(text)
        return value

    @model_validator(mode="after")
    def _inside(self) -> "SheetSpec":
        if len(self.columns) * len(self.rows) > MAX_CELLS:
            raise ValueError("a sheet has more places than a grid has cells")
        for tile in self.tiles:
            if tile.column >= len(self.columns) or tile.row >= len(self.rows):
                raise ValueError("a cell of a sheet is outside its columns or rows")
        return self


class BlocksCell(BaseModel):
    """One cell of a `blocks` run: its file, what it is (the reference, a group of blocks scaled,
    or the LoRA off) and the texts of its row in `blocks.csv` (`blocks` and `value` are empty for
    the reference and the LoRA off)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    file: str
    role: Literal["ref", "group", "off"]
    label: str
    blocks: str
    value: str

    @field_validator("file")
    @classmethod
    def _cell_file(cls, value: str) -> str:
        if not _BLOCKS_CELL_NAME.fullmatch(value):
            raise ValueError("a cell of blocks is a cell_NN.png file of the grid folder")
        return value

    @field_validator("label", "blocks", "value")
    @classmethod
    def _text(cls, value: str) -> str:
        return _plain(value)


class BlocksSpec(BaseModel):
    """The cells of a `blocks` run in order: the reference, the groups, the LoRA off. With it the
    script scores the cells against the reference and writes the difference images and
    `blocks.csv` before it draws the sheet."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    cells: tuple[BlocksCell, ...] = Field(min_length=3, max_length=MAX_CELLS)  # ref, 1+ groups, off

    @model_validator(mode="after")
    def _roles(self) -> "BlocksSpec":
        roles = [cell.role for cell in self.cells]
        if roles[0] != "ref" or roles[-1] != "off" or any(r != "group" for r in roles[1:-1]):
            raise ValueError("the cells of blocks are the reference, the groups and the LoRA off")
        if len({cell.file for cell in self.cells}) != len(self.cells):
            raise ValueError("a cell of blocks is named twice")
        return self


class SheetJob(BaseModel):
    """The sheets to build in `folder`, each cell drawn in a box of the given size. `blocks` is
    set for `blocks`: the cells are then scored first (`BlocksSpec`)."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    folder: AbsolutePath
    tile_width: int = Field(ge=1, le=TILE_SIDE)
    tile_height: int = Field(ge=1, le=TILE_SIDE)
    sheets: tuple[SheetSpec, ...] = Field(min_length=1, max_length=MAX_CELLS)
    blocks: BlocksSpec | None = None


def create_sheet_job_file(work_dir: Path, job: SheetJob) -> Path:
    """The new private file of `work_dir` that carries `job` (see `create_job_file`)."""
    return create_job_file(work_dir, job, GRID_JOB_PREFIX)


def parse_job[J: BaseModel](model: type[J], data: bytes, source: Path, noun: str) -> J:
    """The `model` that `data` (read from `source`) holds; MergeJobError naming the first wrong
    values when it is not one."""
    try:
        return model.model_validate_json(data)
    except ValidationError as exc:
        found = exc.errors(include_input=False, include_url=False)
        shown = [
            ".".join(short_text(p) if isinstance(p, str) else str(p) for p in item["loc"])
            + f": {item['msg']}"
            for item in found[:_MAX_SHOWN_PROBLEMS]
        ]
        raise MergeJobError(
            message(
                source,
                f"it is not a valid {noun} ({'; '.join(shown)})",
                "Run the command again: the app makes this file for each run",
            )
        ) from exc


def read_sheet_job_file(path: str | Path) -> SheetJob:
    """The job in the file at `path`; MergeJobError when it cannot be read or is not a valid
    sheet request."""
    source = Path(path)
    return parse_job(
        SheetJob, read_job_bytes(source, MAX_SHEET_JOB_BYTES, f"the {_NOUN}"), source, _NOUN
    )
