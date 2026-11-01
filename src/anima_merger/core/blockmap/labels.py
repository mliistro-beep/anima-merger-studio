"""The labels file: which kind of LoRA lives in which folder.

A UTF-8 CSV (a BOM is tolerated) with the header `path,type,note` and one row per FOLDER: the
absolute path of a training run, its type (character, style, concept, detail or other) and an
optional short note (for example `artist`). A LoRA file gets the label of the closest folder
above it. The file is hashed while it is read, so the outputs can name exactly which labels were
used.
"""

import csv
import hashlib
import io
import os
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from anima_merger.core.blockmap.errors import BlockMapError
from anima_merger.core.messages import message

LabelType = Literal["character", "style", "concept", "detail", "other"]
LABEL_TYPES: tuple[LabelType, ...] = get_args(LabelType)
LABELS_HEADER = ("path", "type", "note")
MAX_LABELS_BYTES = 1024 * 1024
MAX_LABEL_ROWS = 10_000
MAX_NOTE_CHARS = 200
_VALUE_ERROR_PREFIX = "Value error, "


class LabelsError(BlockMapError):
    """The labels file cannot be used; the message names the line and what to change."""


_FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp"})  # controls, invisible, separators


def _has_control_characters(text: str) -> bool:
    """True for control characters, invisible format characters (zero-width, text direction
    overrides, tags) and line or paragraph separators; accents and other letters are fine."""
    return any(unicodedata.category(char) in _FORBIDDEN_CATEGORIES for char in text)


class LabelRow(BaseModel):
    """One row of the labels file: a folder, its type and an optional note."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    path: Path  # absolute folder, normalised (no `..`), links not resolved
    type: LabelType
    note: str = ""

    @field_validator("path", mode="before")
    @classmethod
    def _absolute_folder(cls, value: object) -> Path:
        if not isinstance(value, str | os.PathLike):
            raise ValueError("the path must be text")
        text = os.fspath(value)
        if _has_control_characters(text):
            raise ValueError("the path has control or invisible characters: remove them")
        if not os.path.isabs(text):
            raise ValueError("the path must be absolute (start it with /): write the full folder")
        return Path(os.path.normpath(text))

    @field_validator("note")
    @classmethod
    def _plain_note(cls, value: str) -> str:
        if len(value) > MAX_NOTE_CHARS:
            raise ValueError(f"the note is too long (at most {MAX_NOTE_CHARS} characters)")
        if _has_control_characters(value):
            raise ValueError(
                "the note has control or invisible characters (such as line breaks): remove them"
            )
        return value


class LoraLabels(BaseModel):
    """The rows of a labels file, in file order, with the SHA-256 of the file they came from."""

    model_config = ConfigDict(frozen=True)

    rows: tuple[LabelRow, ...]
    sha256: str  # hex digest of the bytes of the file
    source: Path


def _fail(path: Path, problem: str, advice: str) -> LabelsError:
    return LabelsError(message(path, problem, advice))


def _read_bytes(path: Path) -> bytes:
    try:
        with path.open("rb") as handle:
            data = handle.read(MAX_LABELS_BYTES + 1)
    except OSError as exc:
        raise _fail(
            path,
            f"the labels file could not be read ({exc.strerror or exc})",
            "Check the path and the permissions of the file",
        ) from exc
    if len(data) > MAX_LABELS_BYTES:
        raise _fail(
            path,
            f"the labels file is too large (more than {MAX_LABELS_BYTES} bytes)",
            "Keep one row per folder, not per file",
        )
    return data


def _row_error(path: Path, line: int, error: ValidationError) -> LabelsError:
    first = error.errors()[0]
    field = str(first["loc"][0]) if first["loc"] else "row"
    if field == "type":
        shown = first.get("input", "")
        problem = f"unknown type {str(shown)!r}; the allowed types are {', '.join(LABEL_TYPES)}"
        return _fail(path, f"line {line}: {problem}", "Fix the type in that line")
    text = first["msg"].removeprefix(_VALUE_ERROR_PREFIX)
    return _fail(path, f"line {line}: {text}", "Fix that line of the labels file")


def _parse_row(path: Path, line: int, cells: list[str]) -> LabelRow:
    if len(cells) != len(LABELS_HEADER):
        raise _fail(
            path,
            f"line {line}: this row has {len(cells)} columns instead of 3 (path,type,note)",
            "Write every row as path,type,note (leave the note empty if there is none) "
            "and put quotes around a path that contains a comma",
        )
    try:
        return LabelRow(path=Path(cells[0]), type=cells[1], note=cells[2])
    except ValidationError as error:
        raise _row_error(path, line, error) from None


def _rows(path: Path, text: str) -> list[LabelRow]:
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows: list[LabelRow] = []
    seen: dict[Path, int] = {}
    try:
        header = next((cells for cells in reader if cells), None)
        if header is None or tuple(header) != LABELS_HEADER:
            raise _fail(
                path,
                "the first line must be exactly the header path,type,note",
                "Add that header line at the top of the labels file",
            )
        for cells in reader:
            if not cells:
                continue  # a blank line
            line = reader.line_num
            if len(rows) >= MAX_LABEL_ROWS:
                raise _fail(
                    path,
                    f"too many rows (more than {MAX_LABEL_ROWS})",
                    "Keep one row per folder, not per file",
                )
            row = _parse_row(path, line, cells)
            if row.path in seen:
                raise _fail(
                    path,
                    f"line {line}: the folder {str(row.path)!r} is already listed on "
                    f"line {seen[row.path]}",
                    "List every folder once",
                )
            seen[row.path] = line
            rows.append(row)
    except csv.Error as exc:
        raise _fail(
            path,
            f"line {reader.line_num}: the CSV text is malformed ({exc})",
            "Check the quotes around the cells of that line",
        ) from exc
    return rows


def read_labels(path: str | os.PathLike[str]) -> LoraLabels:
    """Read and validate a labels file; raise LabelsError naming the line of any problem."""
    source = Path(os.path.abspath(path))
    data = _read_bytes(source)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise _fail(
            source,
            "the labels file is not valid UTF-8 text",
            "Save the file again as UTF-8 (CSV UTF-8 in a spreadsheet)",
        ) from exc
    return LoraLabels(
        rows=tuple(_rows(source, text)), sha256=hashlib.sha256(data).hexdigest(), source=source
    )


def label_for(labels: LoraLabels, lora_path: str | os.PathLike[str]) -> LabelRow | None:
    """The row of the closest folder above the file, or None. Links are not resolved."""
    file_path = Path(os.path.normpath(os.path.abspath(lora_path)))
    folders = set(file_path.parents)
    matches = [row for row in labels.rows if row.path in folders]
    return max(matches, key=lambda row: len(row.path.parts), default=None)


@dataclass(frozen=True)
class LabelUsage:
    """What the labels did to a set of LoRA files (information, never an error)."""

    labeled_files: int  # files that got the label of a row
    unlabeled_files: int  # files with no row above them
    unused_rows: tuple[Path, ...]  # folders of the rows that labeled no file, in file order


def label_usage(labels: LoraLabels, lora_paths: Iterable[str | os.PathLike[str]]) -> LabelUsage:
    """Count the files that got a label and the rows that labeled none of them.

    A row is unused when no file got its label: its folder holds none of the files, or a row of
    a closer folder took them. The labels file may legitimately list folders that were not
    scanned, so unused rows are information, not a problem.
    """
    used: set[Path] = set()
    labeled = unlabeled = 0
    for path in lora_paths:
        row = label_for(labels, path)
        if row is None:
            unlabeled += 1
        else:
            labeled += 1
            used.add(row.path)
    unused = tuple(row.path for row in labels.rows if row.path not in used)
    return LabelUsage(labeled, unlabeled, unused)
