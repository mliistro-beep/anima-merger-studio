"""The cells of a grid: the request of each image, made from the base request and the axes.

The cells come in reading order (x changes fastest, then y, then z). Each is named by its position
on the axes (`cell_<x>-<y>[-<z>].png`, from 01, padded for the longest axis), so a name stays the
same for a given definition. A value is applied by building the request again from its values,
so the limits of the request are checked for every cell and the first wrong value is named.
The cells that share a model are found by `group_cells`: they are made one after the other with
the model loaded once.
"""

import itertools
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.preview.grid_axes import SCALE_NAME, Axis, AxisError, strength_number
from anima_merger.preview.request import (
    BlockScale,
    GenerationRequest,
    GenerationRequestError,
    generation_request,
)

MIN_INDEX_DIGITS = 2
NAME_PREFIX = "cell_"
NAME_SUFFIX = ".png"
_INT_FIELDS = {"seed": "seed", "steps": "steps"}
_FLOAT_FIELDS = {"cfg": "cfg", "flow_shift": "flow_shift"}
_MERGE_FIELDS = {"method": "method", "preset": "preset"}


@dataclass(frozen=True)
class Cell:
    """One image of the grid: its number from 1, its file name, what each axis said for it and
    its request."""

    number: int
    file_name: str
    values: tuple[tuple[str, str], ...]
    request: GenerationRequest


@dataclass(frozen=True)
class ScaleTarget:
    """What the scale axis scales: the LoRA (counting from 0) and the blocks of it that are
    really scaled (in increasing order)."""

    lora: int
    blocks: tuple[int, ...]


UNSCALED = 1.0  # a block scale of 1 is the LoRA as it is: no scale at all


def request_values(request: GenerationRequest) -> dict[str, object]:
    """The values `generation_request` takes, to make a changed copy that is checked again."""
    values = {name: getattr(request, name) for name in GenerationRequest.model_fields}
    values["loras"] = [
        {"path": lora.path, "strength": lora.strength, "block_scale": lora.block_scale}
        for lora in request.loras
    ]
    values["merge"] = None if request.merge is None else request.merge.model_dump()
    return values


def _merge_with(values: dict[str, object], **changes: object) -> dict[str, object]:
    merge = values["merge"]
    if not isinstance(merge, dict):  # the parser refuses these axes without --merge
        raise GenerationRequestError("This axis needs --merge. Use --merge instead of --model")
    return {**values, "merge": {**merge, **changes}}


def _with_strength(values: dict[str, object], number: int, text: str) -> dict[str, object]:
    loras = list(values["loras"])  # type: ignore[call-overload]
    loras[number - 1] = {**loras[number - 1], "strength": float(text)}
    return {**values, "loras": loras}


def _with_scale(
    values: dict[str, object], target: ScaleTarget | None, text: str
) -> dict[str, object]:
    """The LoRA of `target` with its blocks scaled by `text`; a value of exactly 1 is no scale (the
    cell is the same as an unscaled one, and loads the model the same way), and without a target
    (the plan has a problem to report) the values change nothing."""
    if target is None:
        return values
    number = float(text)
    loras = list(values["loras"])  # type: ignore[call-overload]
    scale = None if number == UNSCALED else BlockScale(blocks=target.blocks, value=number)
    loras[target.lora] = {**loras[target.lora], "block_scale": scale}
    return {**values, "loras": loras}


def _with_model(
    values: dict[str, object], text: str, blocks_of: Mapping[Path, int]
) -> dict[str, object]:
    path = Path(os.path.abspath(text))
    if path not in blocks_of:
        raise GenerationRequestError(
            f"The block count of {text} is not known, so it cannot be used as a model of the "
            "grid. Check that the file is an Anima checkpoint"
        )
    return {**values, "checkpoint": path, "blocks": blocks_of[path]}


def apply_value(
    values: dict[str, object],
    axis: Axis,
    text: str,
    blocks_of: Mapping[Path, int],
    scale: ScaleTarget | None = None,
) -> dict[str, object]:
    """`values` with the value `text` of `axis`; AxisError for text that is not a number (the
    axes are checked before, so that does not happen from the command line)."""
    try:
        return _apply(values, axis, text, blocks_of, scale)
    except GenerationRequestError:
        raise
    except ValueError as error:
        kind = "a whole number" if axis.name in _INT_FIELDS else "a number"
        raise AxisError(
            f"--{axis.flag} {axis.name}: {text[:40]!r} is not {kind}. Write plain numbers like "
            "1,2,3 (an optional minus and digits, with a point for decimals)"
        ) from error


def _apply(
    values: dict[str, object],
    axis: Axis,
    text: str,
    blocks_of: Mapping[Path, int],
    scale: ScaleTarget | None,
) -> dict[str, object]:
    name = axis.name
    if name == SCALE_NAME:
        return _with_scale(values, scale, text)
    number = strength_number(name)
    if number is not None:
        return _with_strength(values, number, text)
    if name in _INT_FIELDS:
        return {**values, name: int(text)}
    if name in _FLOAT_FIELDS:
        return {**values, name: float(text)}
    if name == "sampler":
        return {**values, "sampler": text}
    if name == "prompt":
        first = axis.values[0]
        return {**values, "prompt": str(values["prompt"]).replace(first, text)}
    if name == "weight":
        return _merge_with(values, weights=f"global={text}")
    if name in _MERGE_FIELDS:
        return _merge_with(values, **{name: text})
    return _with_model(values, text, blocks_of)  # model


def index_digits(axes: Sequence[Axis]) -> int:
    return max(MIN_INDEX_DIGITS, *(len(str(len(axis.values))) for axis in axes))


def cell_file_name(positions: Sequence[int], digits: int) -> str:
    """The name of the cell at `positions` (from 1, x first)."""
    return NAME_PREFIX + "-".join(f"{p:0{digits}d}" for p in positions) + NAME_SUFFIX


def expand_cells(
    base: GenerationRequest,
    axes: Sequence[Axis],
    blocks_of: Mapping[Path, int],
    scale: ScaleTarget | None = None,
) -> tuple[Cell, ...]:
    """Every cell of the grid, in reading order; GenerationRequestError names the first value
    that the request cannot take. `scale` says what a scale axis scales."""
    digits = index_digits(axes)
    start = request_values(base)
    # product() changes its last item fastest: the axes are reversed so that x does
    steps = itertools.product(*(list(enumerate(axis.values, 1)) for axis in reversed(axes)))
    cells = []
    for number, combination in enumerate(steps, 1):
        picked = list(reversed(combination))
        values = start
        for axis, (_, text) in zip(axes, picked, strict=True):
            values = apply_value(values, axis, text, blocks_of, scale)
        cells.append(
            Cell(
                number,
                cell_file_name([position for position, _ in picked], digits),
                tuple((axis.name, text) for axis, (_, text) in zip(axes, picked, strict=True)),
                generation_request(values),
            )
        )
    return tuple(cells)


def load_key(request: GenerationRequest) -> tuple[object, ...]:
    """What makes two cells need the same loaded model: the checkpoint or the merge, and the
    LoRAs with their strengths and block scales (sd-scripts fuses them into the weights while it
    loads, and the scale is applied to the LoRA as it is read)."""
    model = request.checkpoint if request.merge is None else request.merge.model_dump_json()
    loras = tuple((lora.path, lora.strength, lora.block_scale) for lora in request.loras)
    return (model, request.blocks, loras)


def group_cells[T](
    items: Sequence[T], request_of: Callable[[T], GenerationRequest]
) -> tuple[tuple[T, ...], ...]:
    """`items` grouped by what they load, the groups in the order of their first item and the
    items in their own order: each group loads the model once, so the loads are the groups."""
    groups: dict[tuple[object, ...], list[T]] = {}
    for item in items:
        groups.setdefault(load_key(request_of(item)), []).append(item)
    return tuple(tuple(group) for group in groups.values())


__all__ = [
    "Cell",
    "ScaleTarget",
    "apply_value",
    "cell_file_name",
    "expand_cells",
    "group_cells",
    "index_digits",
    "load_key",
    "request_values",
]
