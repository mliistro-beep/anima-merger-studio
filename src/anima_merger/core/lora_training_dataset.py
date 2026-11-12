"""The dataset a LoRA says it was trained on: folders, image counts and resolution.

All of it comes from the metadata, which is untrusted text: `ss_dataset_dirs` is parsed with
pydantic (strict whole numbers of 0 to `MAX_COUNT`, at most `MAX_FOLDERS` folders, at most
`MAX_DIRS_CHARS` characters), the resolution from the first source that holds a plausible size
(each side from `MIN_SIDE` to `MAX_SIDE`): `modelspec.resolution` ("1024x1024"), `ss_resolution`
("(1024, 1024)"), then the first dataset of `ss_datasets`. Text that does not fit is reported as
not readable (never raised). The numbers are what the training tool declared: probable, not
counted on the disk.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Final

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    TypeAdapter,
    ValidationError,
)

from anima_merger.core.escape import escape_for_record
from anima_merger.core.lora_setting import Kind, Setting, read_settings

DIRS_KEY: Final = "ss_dataset_dirs"
DATASETS_KEY: Final = "ss_datasets"
MAX_FOLDERS: Final = 500
MAX_DIRS_CHARS: Final = 262_144
MAX_DATASETS_CHARS: Final = 4 * 1024 * 1024
MAX_COUNT: Final = 10**9
MAX_FOLDER_CHARS: Final = 120
MIN_SIDE: Final = 8
MAX_SIDE: Final = 16384

_COUNT_SETTINGS: tuple[tuple[str, Kind], ...] = (
    ("ss_num_train_images", "int"),
    ("ss_num_reg_images", "int"),
)
_Count = Annotated[StrictInt, Field(ge=0, le=MAX_COUNT)]
_RESOLUTION = re.compile(r"([0-9]{1,5})x([0-9]{1,5})")
_RESOLUTION_TUPLE = re.compile(r"\(?\s*([0-9]{1,5})\s*,\s*([0-9]{1,5})\s*\)?")


class _Folder(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    n_repeats: _Count | None = None
    img_count: _Count | None = None


class _Dataset(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    resolution: tuple[StrictInt, StrictInt] | None = None


_DirsAdapter: TypeAdapter[dict[str, _Folder]] = TypeAdapter(dict[StrictStr, _Folder])
_DatasetsAdapter: TypeAdapter[list[_Dataset]] = TypeAdapter(list[_Dataset])


@dataclass(frozen=True)
class DatasetFolder:
    """One training folder: its name (escaped), the repeats and the image count it declares."""

    folder: str
    repeats: int | None
    images: int | None


@dataclass(frozen=True)
class DatasetInfo:
    """The dataset as declared. `folders_readable` is None when the file has no folder list."""

    folders: tuple[DatasetFolder, ...] = ()
    folders_total: int = 0
    folders_readable: bool | None = None
    settings: tuple[Setting, ...] = ()  # the counts of training and regularization images
    resolution: str | None = None  # "WIDTHxHEIGHT"


def parse_dataset_dirs(text: str) -> dict[str, tuple[int | None, int | None]] | None:
    """folder name (raw) -> (repeats, image count) from `ss_dataset_dirs`, or None when the text
    is too long, not valid JSON, not the expected shape, has impossible numbers or too many
    folders. A folder may lack either number."""
    if len(text) > MAX_DIRS_CHARS:
        return None
    try:
        folders = _DirsAdapter.validate_json(text)
    except (ValidationError, ValueError, RecursionError):
        return None
    if len(folders) > MAX_FOLDERS:
        return None
    return {name: (folder.n_repeats, folder.img_count) for name, folder in folders.items()}


def _size(width: int, height: int) -> str | None:
    if all(MIN_SIDE <= side <= MAX_SIDE for side in (width, height)):
        return f"{width}x{height}"
    return None


def _from_text(pattern: re.Pattern[str], text: str | None) -> str | None:
    match = None if text is None else pattern.fullmatch(text)
    return None if match is None else _size(*(int(side) for side in match.groups()))


def _from_datasets(text: str | None) -> str | None:
    if text is None or len(text) > MAX_DATASETS_CHARS:
        return None
    try:
        datasets = _DatasetsAdapter.validate_json(text)
    except (ValidationError, ValueError, RecursionError):
        return None
    sizes = (d.resolution for d in datasets if d.resolution is not None)
    first = next(sizes, None)
    return None if first is None else _size(*first)


def _resolution(metadata: Mapping[str, str]) -> str | None:
    return (
        _from_text(_RESOLUTION, metadata.get("modelspec.resolution"))
        or _from_text(_RESOLUTION_TUPLE, metadata.get("ss_resolution"))
        or _from_datasets(metadata.get(DATASETS_KEY))
    )


def read_dataset(metadata: Mapping[str, str]) -> DatasetInfo:
    """The dataset part of the training settings of a file (never raises)."""
    text = metadata.get(DIRS_KEY)
    parsed = None if text is None else parse_dataset_dirs(text)
    folders = tuple(
        DatasetFolder(escape_for_record(name, limit=MAX_FOLDER_CHARS), repeats, images)
        for name, (repeats, images) in (parsed or {}).items()
    )
    return DatasetInfo(
        folders=folders,
        folders_total=len(folders),
        folders_readable=None if text is None else parsed is not None,
        settings=read_settings(metadata, _COUNT_SETTINGS),
        resolution=_resolution(metadata),
    )
