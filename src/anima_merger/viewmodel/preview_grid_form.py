"""The Grid mode of the Preview page: the axes and the arguments of the `grid` job (no Qt).

The grid takes the base of the Image mode (`preview_form.source_parts`: the checkpoint or a
temporary merge, the prompts, the LoRAs and the values) and up to three axes, X, Y and Z, each a
name and its values (`grid --x NAME=V1,V2`). The values are typed separated by commas; spaces
around them and a comma at the end are forgiven. The model axis takes files chosen one by one
instead; a path with a comma is refused, since `grid` reads every comma as the end of a value. Each
value is checked here with a message in the words of the page, then the rules of the axes of a
temporary merge (`preview_grid_merge`), then the rules of the command
(`preview.grid_axes.check_axes`) are applied as they are.
"""

import os
import re
import secrets
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

from anima_merger.core.methods_registry import METHODS
from anima_merger.core.weights_names import MAX_WEIGHT
from anima_merger.core.weights_presets import PRESETS
from anima_merger.i18n import N_, t
from anima_merger.jobs.spec import JobOption, JobSpec, job_args
from anima_merger.preview.block_ranges import BlockListError, parse_block_selection
from anima_merger.preview.grid_axes import (
    MAX_CELLS,
    MERGE_NAMES,
    MODEL_SUFFIX,
    SCALE_LIMIT,
    SCALE_NAME,
    Axis,
    AxisError,
    AxisFacts,
    check_axes,
    strength_number,
)
from anima_merger.preview.request import (
    MAX_CFG,
    MAX_FLOW_SHIFT,
    MAX_SEED,
    MAX_STEPS,
    SAMPLERS,
)
from anima_merger.viewmodel.preview_form import (
    InvalidPreviewForm,
    PreviewForm,
    final_prompt,
    parse_cfg,
    parse_flow_shift,
    parse_seed,
    parse_steps,
    source_name,
    source_parts,
)
from anima_merger.viewmodel.preview_grid_merge import (
    axis_problem,
    check_merge_axes,
    merge_axis_notes,
    merge_for_axes,
)
from anima_merger.viewmodel.preview_merge import TemporaryMerge, weight_flags

SIMPLE_NAMES: Final = ("seed", "steps", "cfg", "sampler", "prompt")
ADVANCED_NAMES: Final = ("flow_shift", "model", SCALE_NAME)
DEFAULT_RANDOM_SEEDS: Final = 4
MAX_RANDOM_SEEDS: Final = 20
_PLAIN_NUMBER = re.compile(r"-?[0-9]+(\.[0-9]+)?")

_REFUSED: Final = {
    "seed": N_("{axis}: {value} is not a seed. The seeds are whole numbers from 0 to {maximum}."),
    "steps": N_("{axis}: {value} cannot be used. The steps are whole numbers from 1 to {maximum}."),
    "cfg": N_(
        "{axis}: {value} cannot be used. The CFG values are numbers from 0 to {maximum}, "
        "written with a point (such as 6.5)."
    ),
    "flow_shift": N_(
        "{axis}: {value} cannot be used. The flow shift values are numbers above 0 and up to "
        "{maximum}, written with a point."
    ),
    "strength": N_(
        "{axis}: {value} cannot be used. The strengths are numbers from -{maximum} to "
        "{maximum}, written with a point (such as 0.8)."
    ),
    "weight": N_(
        "{axis}: {value} cannot be used. The weights of the merge are numbers from -{maximum} to "
        "{maximum}, written with a point (such as 0.3)."
    ),
    SCALE_NAME: N_(
        "{axis}: {value} cannot be used. The scales are numbers from -{maximum} to {maximum}, "
        "written with a point (0 removes the blocks, 1 leaves them as they are)."
    ),
}


@dataclass(frozen=True)
class GridAxisRow:
    name: str = ""  # "" when the axis is not used
    values: str = ""  # typed, separated by commas
    models: tuple[str, ...] = ()  # the files of a model axis


@dataclass(frozen=True)
class GridForm:
    x: GridAxisRow = GridAxisRow("seed")
    y: GridAxisRow = GridAxisRow()
    z: GridAxisRow = GridAxisRow()
    scale_blocks: str = ""  # the blocks of the scale axis, such as 12-15
    scale_lora: str = "1"  # the LoRA it scales, from 1

    def rows(self) -> tuple[tuple[str, GridAxisRow], ...]:
        return (("x", self.x), ("y", self.y), ("z", self.z))


def axis_names(lora_count: int, *, advanced: bool, merging: bool = False) -> tuple[str, ...]:
    """The names the page offers: a strength for each LoRA, and more in Advanced mode; with a
    temporary merge the axes of the merge (weight, method, preset) instead of the model axis."""
    strengths = tuple(f"strength{number}" for number in range(1, lora_count + 1))
    if not advanced:
        return (*SIMPLE_NAMES, *strengths)
    extra = tuple(name for name in ADVANCED_NAMES if not (merging and name == "model"))
    return (*SIMPLE_NAMES, *strengths, *extra, *(MERGE_NAMES if merging else ()))


def _values(row: GridAxisRow) -> tuple[str, ...]:
    if row.name == "model":
        return tuple(os.path.abspath(path.strip()) for path in row.models if path.strip())
    return tuple(value.strip() for value in row.values.split(",") if value.strip())


def used_axes(grid: GridForm) -> tuple[Axis, ...]:
    """The axes with a name, X first; InvalidPreviewForm when X is empty, when Z is set without
    Y, when an axis has no values or when a name is on two axes."""
    axes: list[Axis] = []
    gap = False
    for flag, row in grid.rows():
        if not row.name:
            if flag == "x":
                text = t("Choose what changes along X (the columns), for example the seed.")
                raise axis_problem(flag, text)
            gap = True
            continue
        if gap:
            raise axis_problem(flag, t("Z is set while Y is empty. Fill Y first, or clear Z."))
        if row.name in (other.name for other in axes):
            text = t(
                "{name} is chosen twice, on two axes. Put all its values on one axis and choose "
                "something else for {axis}.",
                name=row.name,
                axis=flag.upper(),
            )
            raise axis_problem(flag, text)
        values = _values(row)
        if not values:
            text = t(
                "{axis} has no values. Write them separated by commas, such as 1,2,3.",
                axis=flag.upper(),
            )
            raise axis_problem(flag, text)
        axes.append(Axis(flag, row.name, values))
    return tuple(axes)


def cell_count(grid: GridForm) -> int | None:
    """The number of images of the grid, or None while its axes cannot be read."""
    try:
        axes = used_axes(grid)
    except InvalidPreviewForm:
        return None
    total = 1
    for axis in axes:
        total *= len(axis.values)
    return total


def merge_notes(merge: TemporaryMerge | None, grid: GridForm) -> tuple[str, ...]:
    """What the page says about the weights of `merge` with these axes; nothing while the axes
    cannot be read."""
    try:
        axes = used_axes(grid)
    except InvalidPreviewForm:
        return ()
    return merge_axis_notes(merge, axes)


# -- the values of one axis ------------------------------------------------------------------


def _plain_number(value: str, limit: float = SCALE_LIMIT) -> float:
    number = float(value) if _PLAIN_NUMBER.fullmatch(value) else float("nan")
    if not abs(number) <= limit:  # NaN fails too
        raise ValueError(value)
    return number


def _weight(value: str) -> float:
    """A global weight of the merge, within the limit of every weight (`core.weights_names`)."""
    return _plain_number(value, MAX_WEIGHT)


_READERS: Final[dict[str, tuple[Callable[[str], float | int | None], float]]] = {
    "seed": (lambda value: parse_seed(value, "seed"), MAX_SEED),
    "steps": (lambda value: parse_steps(value, "steps"), MAX_STEPS),
    "cfg": (lambda value: parse_cfg(value, "cfg"), MAX_CFG),
    "weight": (_weight, MAX_WEIGHT),
    "flow_shift": (lambda value: parse_flow_shift(value, "flow-shift"), MAX_FLOW_SHIFT),
    "strength": (_plain_number, SCALE_LIMIT),
    SCALE_NAME: (_plain_number, SCALE_LIMIT),
}


def _shown(number: float) -> str:
    """A limit as the messages write it: 30, 0.5 or 4294967295 (never 4.29e+09)."""
    return str(int(number)) if float(number).is_integer() else f"{number:g}"


def _numbers(axis: Axis, kind: str) -> None:
    read, maximum = _READERS[kind]
    seen: dict[float | int | None, str] = {}  # 1 and 1.0 are the same key
    for value in axis.values:
        try:
            number = read(value)  # never None: the values are not empty
        except (InvalidPreviewForm, ValueError):
            text = t(_REFUSED[kind], axis=axis.flag.upper(), value=value, maximum=_shown(maximum))
            raise axis_problem(axis.flag, text) from None
        if number in seen:
            text = t(
                "{axis}: {first} and {second} are the same value, which would make the same "
                "image twice. Give each value once.",
                axis=axis.flag.upper(),
                first=seen[number],
                second=value,
            )
            raise axis_problem(axis.flag, text)
        seen[number] = value


def _check_strength(base: PreviewForm, axis: Axis) -> None:
    number = strength_number(axis.name) or 0
    if number > len(base.loras):
        text = t(
            "{axis} changes the strength of LoRA {number}, but there is no LoRA {number} in the "
            "list. Add it, or choose another axis.",
            axis=axis.flag.upper(),
            number=number,
        )
        raise axis_problem(axis.flag, text)
    _numbers(axis, "strength")


def _check_texts(base: PreviewForm, axis: Axis) -> None:
    if len(set(axis.values)) != len(axis.values):
        text = t(
            "{axis} lists the same value twice, which would make the same image twice. Give "
            "each value once.",
            axis=axis.flag.upper(),
        )
        raise axis_problem(axis.flag, text)
    for value in axis.values:
        _check_text(base, axis, value)


def _check_text(base: PreviewForm, axis: Axis, value: str) -> None:
    flag = axis.flag.upper()
    if axis.name == "method" and value not in METHODS:
        names = ", ".join(METHODS)
        text = t(
            "{axis}: {value} is not a method. Use {names}.", axis=flag, value=value, names=names
        )
        raise axis_problem(axis.flag, text)
    if axis.name == "preset" and value not in PRESETS:
        names = ", ".join(PRESETS)
        text = t(
            "{axis}: {value} is not a preset. Use {names}.", axis=flag, value=value, names=names
        )
        raise axis_problem(axis.flag, text)
    if axis.name == "sampler" and value not in SAMPLERS:
        names = ", ".join(SAMPLERS)
        text = t(
            "{axis}: {value} is not a sampler. Use {names}.", axis=flag, value=value, names=names
        )
        raise axis_problem(axis.flag, text)
    if axis.name == "model" and "," in value:
        text = t(
            "{axis}: the path of {value} has a comma, and the grid command reads a comma as the "
            "end of a value. Rename the file or its folder without commas, or move it.",
            axis=flag,
            value=Path(value).name,
        )
        raise axis_problem(axis.flag, text)
    if axis.name == "model" and not value.endswith(MODEL_SUFFIX):
        text = t(
            "{axis}: {value} is not a checkpoint: choose files that end in {suffix}.",
            axis=flag,
            value=Path(value).name,
            suffix=MODEL_SUFFIX,
        )
        raise axis_problem(axis.flag, text)
    if axis.name == "prompt" and value == axis.values[0] and value not in final_prompt(base):
        text = t(
            "{axis}: the first value, {value}, is not in the prompt. It is the text each value "
            "replaces, so write it as it is in the prompt (for example the prompt 'a red dress' "
            "with the values red,blue).",
            axis=flag,
            value=value,
        )
        raise axis_problem(axis.flag, text)


def _check_axis(base: PreviewForm, axis: Axis) -> None:
    if strength_number(axis.name) is not None:
        _check_strength(base, axis)
    elif axis.name in _READERS:
        _numbers(axis, axis.name)
    else:
        _check_texts(base, axis)


# -- the scale axis --------------------------------------------------------------------------


def _scale_options(base: PreviewForm, grid: GridForm, axes: Sequence[Axis]) -> list[JobOption]:
    names = [axis.name for axis in axes]
    if SCALE_NAME not in names:
        return []
    flag = axes[names.index(SCALE_NAME)].flag
    if "model" in names:
        text = t(
            "The scale axis cannot go with a model axis: the blocks a LoRA has weights in depend "
            "on the model. Keep one checkpoint and make a grid for each."
        )
        raise axis_problem(flag, text)
    blocks = grid.scale_blocks.strip()
    try:
        parse_block_selection(blocks)
    except BlockListError:
        text = t(
            "Write the blocks the scale axis changes as blocks and ranges, such as 12-15 or "
            "8-11,16-19."
        )
        raise axis_problem(flag, text) from None
    lora = grid.scale_lora.strip()
    if not (lora.isascii() and lora.isdigit() and 1 <= int(lora) <= len(base.loras)):
        text = t(
            "The scale axis changes LoRA {number}, which is not in the list. Choose one of the "
            "LoRAs of the list.",
            number=lora,
        )
        raise axis_problem(flag, text)
    return [("--scale-blocks", blocks), ("--scale-lora", lora)]


# -- the job ---------------------------------------------------------------------------------


def axis_options(base: PreviewForm, grid: GridForm) -> list[JobOption]:
    """`--x`, `--y`, `--z` and the options of the scale axis; InvalidPreviewForm, with the field
    of the axis, for the first problem."""
    axes = used_axes(grid)
    for axis in axes:
        _check_axis(base, axis)
    check_merge_axes(base.merge, axes)
    scale = _scale_options(base, grid, axes)
    total = cell_count(grid) or 0
    if total > MAX_CELLS:
        text = t(
            "The grid would have {count} images, and the limit is {maximum}. Give fewer values, "
            "or clear an axis.",
            count=total,
            maximum=MAX_CELLS,
        )
        raise axis_problem("x", text)
    facts = AxisFacts(
        prompt=final_prompt(base),
        lora_count=len(base.loras),
        merging=base.merge is not None,
        weight_options=(
            () if base.merge is None else weight_flags(merge_for_axes(base.merge, axes))
        ),
        scale_blocks=bool(scale),
    )
    try:
        check_axes(axes, facts)
    except AxisError as problem:  # a rule of the command the page does not word itself
        raise axis_problem("x", str(problem)) from problem
    return [*((f"--{a.flag}", f"{a.name}={','.join(a.values)}") for a in axes), *scale]


def grid_args(
    base: PreviewForm, grid: GridForm, folder: Path | None, *, check: bool = False
) -> tuple[str, ...]:
    """The arguments of the `grid` job: the base, the axes, the folder (none for a check, which
    then shows where a new grid would go)."""
    axes = axis_options(base, grid)
    if base.merge is not None:
        base = replace(base, merge=merge_for_axes(base.merge, used_axes(grid)))
    options, path_lists = source_parts(base)
    options += axes
    if folder is not None:
        options.append(("--out", str(folder)))
    if check:
        options.append("--check")
    return job_args("grid", options=options, path_lists=path_lists)


def grid_job(
    base: PreviewForm, grid: GridForm, folder: Path | None, *, check: bool = False
) -> JobSpec:
    args = grid_args(base, grid, folder, check=check)
    name = source_name(base)
    label = t("Check a grid with {name}", name=name) if check else t("Grid with {name}", name=name)
    return JobSpec(label, args)


def random_seeds(count: int, *, choose: Callable[[int], int] = secrets.randbelow) -> str:
    """`count` different random seeds, separated by commas."""
    seeds: list[int] = []
    while len(seeds) < count:
        seed = choose(MAX_SEED + 1)
        if seed not in seeds:
            seeds.append(seed)
    return ",".join(str(seed) for seed in seeds)
