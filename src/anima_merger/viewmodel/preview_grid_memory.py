"""The axes of the Grid mode, the options of the Blocks mode and the mode of the Preview page,
remembered between runs (no Qt).

The axes are kept in the window's `QSettings` as one JSON text, beside the form of the Image mode
(`preview_memory`) and under a key of their own (decision of the user, 2026-11-26): the name,
the values and the model files of each axis, the blocks and the LoRA of the scale axis; the
options of the Blocks mode have a key of their own too. The
folder of a grid is not kept: each grid gets a new one. What is read back is checked like any
outside data (pydantic, strict, bounded); a text that cannot be trusted gives the default axes.
"""

from typing import Annotated, Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from anima_merger.preview.grid_axes import MAX_CELLS, strength_number
from anima_merger.viewmodel.preview_blocks_form import BlocksForm
from anima_merger.viewmodel.preview_explore_form import MAX_EXPLORE_MODELS, ExploreForm
from anima_merger.viewmodel.preview_grid_form import (
    ADVANCED_NAMES,
    SIMPLE_NAMES,
    GridAxisRow,
    GridForm,
)

MEMORY_VERSION: Final = 1
IMAGE_MODE: Final = "image"
GRID_MODE: Final = "grid"
BLOCKS_MODE: Final = "blocks"
EXPLORE_MODE: Final = "explore"
MODES: Final = (IMAGE_MODE, GRID_MODE, BLOCKS_MODE, EXPLORE_MODE)
_MAX_NAME_CHARS: Final = 32
_MAX_VALUES_CHARS: Final = 4096
_MAX_PATH_CHARS: Final = 4096


class _Axis(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    name: str = Field(default="", max_length=_MAX_NAME_CHARS)
    values: str = Field(default="", max_length=_MAX_VALUES_CHARS)
    models: tuple[Annotated[str, Field(max_length=_MAX_PATH_CHARS)], ...] = Field(
        default=(), max_length=MAX_CELLS
    )


class _Stored(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    version: int = Field(ge=MEMORY_VERSION, le=MEMORY_VERSION)
    x: _Axis = _Axis()
    y: _Axis = _Axis()
    z: _Axis = _Axis()
    scale_blocks: str = Field(default="", max_length=_MAX_VALUES_CHARS)
    scale_lora: str = Field(default="1", max_length=_MAX_NAME_CHARS)


def _axis(row: GridAxisRow) -> _Axis:
    return _Axis(name=row.name, values=row.values, models=row.models)


def grid_to_text(form: GridForm) -> str | None:
    """The axes as the text to keep, or None when they are past the limits of what is kept
    (very long values, too many files): the last text that fitted stays."""
    try:
        stored = _Stored(
            version=MEMORY_VERSION,
            x=_axis(form.x),
            y=_axis(form.y),
            z=_axis(form.z),
            scale_blocks=form.scale_blocks,
            scale_lora=form.scale_lora,
        )
    except ValidationError:
        return None
    return stored.model_dump_json()


def _is_known(name: str) -> bool:
    """A name the page offers without a temporary merge: the axes of a merge (weight, method,
    preset) are dropped, since the merge itself is not remembered."""
    return name in (*SIMPLE_NAMES, *ADVANCED_NAMES) or strength_number(name) is not None


def _row(axis: _Axis, default: GridAxisRow) -> GridAxisRow:
    """The axis, or `default` when its name is not one the page offers (old or damaged data)."""
    if axis.name and not _is_known(axis.name):
        return default
    return GridAxisRow(axis.name, axis.values, axis.models)


def grid_from_text(text: object) -> GridForm:
    """The axes saved in `text`, or the default axes when it cannot be trusted."""
    if not isinstance(text, str) or not text:
        return GridForm()
    try:
        stored = _Stored.model_validate_json(text)
    except ValidationError:
        return GridForm()
    return GridForm(
        x=_row(stored.x, GridForm().x),
        y=_row(stored.y, GridAxisRow()),
        z=_row(stored.z, GridAxisRow()),
        scale_blocks=stored.scale_blocks,
        scale_lora=stored.scale_lora,
    )


class _StoredBlocks(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    version: int = Field(ge=MEMORY_VERSION, le=MEMORY_VERSION)
    lora: str = Field(default="1", max_length=_MAX_NAME_CHARS)
    groups: str = Field(default="", max_length=_MAX_NAME_CHARS)
    value: str = Field(default="", max_length=_MAX_NAME_CHARS)
    blocks: str = Field(default="", max_length=_MAX_VALUES_CHARS)
    lora_path: str = Field(default="", max_length=_MAX_PATH_CHARS)


def blocks_to_text(form: BlocksForm) -> str | None:
    """The options of the Blocks mode as the text to keep, or None past the limits."""
    try:
        stored = _StoredBlocks(
            version=MEMORY_VERSION,
            lora=form.lora,
            groups=form.groups,
            value=form.value,
            blocks=form.blocks,
            lora_path=form.lora_path,
        )
    except ValidationError:
        return None
    return stored.model_dump_json()


def blocks_from_text(text: object) -> BlocksForm:
    """The options saved in `text`, or the defaults when it cannot be trusted."""
    if not isinstance(text, str) or not text:
        return BlocksForm()
    try:
        stored = _StoredBlocks.model_validate_json(text)
    except ValidationError:
        return BlocksForm()
    return BlocksForm(stored.lora, stored.groups, stored.value, stored.blocks, stored.lora_path)


class _StoredExplore(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    version: int = Field(ge=MEMORY_VERSION, le=MEMORY_VERSION)
    models: tuple[Annotated[str, Field(max_length=_MAX_PATH_CHARS)], ...] = Field(
        default=(), max_length=MAX_EXPLORE_MODELS
    )
    method: str = Field(default=ExploreForm().method, max_length=_MAX_NAME_CHARS)
    low: str = Field(default="", max_length=_MAX_NAME_CHARS)
    high: str = Field(default="", max_length=_MAX_NAME_CHARS)
    count: str = Field(default="", max_length=_MAX_NAME_CHARS)
    explore_seed: str = Field(default="", max_length=_MAX_NAME_CHARS)
    new_blocks: str = Field(default=ExploreForm().new_blocks, max_length=_MAX_NAME_CHARS)


def explore_to_text(form: ExploreForm) -> str | None:
    """The options of the Explore mode as the text to keep, or None past the limits."""
    try:
        stored = _StoredExplore(version=MEMORY_VERSION, **form.__dict__)
    except ValidationError:
        return None
    return stored.model_dump_json()


def explore_from_text(text: object) -> ExploreForm:
    """The options saved in `text`, or the defaults when it cannot be trusted."""
    if not isinstance(text, str) or not text:
        return ExploreForm()
    try:
        stored = _StoredExplore.model_validate_json(text)
    except ValidationError:
        return ExploreForm()
    return ExploreForm(**stored.model_dump(exclude={"version"}))


def mode_from_text(text: object) -> str:
    """The mode saved in `text` when the page has it, else the Image mode."""
    return text if isinstance(text, str) and text in MODES else IMAGE_MODE
