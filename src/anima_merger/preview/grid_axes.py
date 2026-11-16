"""The axes of `grid`: what one `--x`, `--y` or `--z` says and the rules that need no file.

An axis is `NAME=VALUE1,VALUE2,...`. Standard library only, so that building the command line
never loads pydantic or torch. What depends on the files (the models, the block counts) or on the
limits of the request is checked later, when the cells are made (`grid_cells.py`); the rules of
the merge methods are checked by the command line (`cli_grid_parser.py`).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from anima_merger.core.errors import AnimaMergerError

MAX_CELLS = 100
MAX_QUEUE_LINES = 50  # the grids of one `grid --queue` (read by `grid_queue.py`)
MAX_INT_DIGITS = 20
AXIS_FLAGS = ("x", "y", "z")
INT_NAMES = ("seed", "steps")
FLOAT_NAMES = ("cfg", "flow_shift")
TEXT_NAMES = ("sampler", "prompt", "method", "preset", "model")
MERGE_NAMES = ("weight", "method", "preset")
FIXED_NAMES = (*INT_NAMES, *FLOAT_NAMES, *TEXT_NAMES, "weight")
STRENGTH_PREFIX = "strength"
MODEL_SUFFIX = ".safetensors"
# The axis of `blocks` is not one a user writes: each value is the whole label of its cell
LABEL_AXIS = "cell"


class AxisError(AnimaMergerError):
    """An axis cannot be used; the message says what is wrong and what to write."""


@dataclass(frozen=True)
class Axis:
    flag: str  # x, y or z
    name: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class AxisFacts:
    """What the axes are checked against: the base command line."""

    prompt: str
    lora_count: int
    merging: bool
    weight_options: tuple[str, ...]  # of --weights, --preset, --random-seed, those given


def strength_number(name: str) -> int | None:
    """N of `strengthN` (a whole number from 1), or None when `name` is not that form."""
    digits = name.removeprefix(STRENGTH_PREFIX)
    if not name.startswith(STRENGTH_PREFIX) or not (digits.isascii() and digits.isdigit()):
        return None
    return int(digits) or None


def _names_text() -> str:
    return ", ".join([*FIXED_NAMES, f"{STRENGTH_PREFIX}N"])


def parse_axis(flag: str, text: str) -> Axis:
    """The axis of `--FLAG text`; AxisError when it is not written as NAME=VALUE1,VALUE2."""
    name, separator, rest = text.partition("=")
    if not separator:
        raise AxisError(
            f"--{flag} {text[:40]!r} is not written as NAME=VALUE1,VALUE2 (for example "
            f"--{flag} seed=1,2,3). Write the name of what changes, an equals sign and the values "
            "separated by commas"
        )
    if not name:
        raise AxisError(f"--{flag} has no name before the equals sign. Use one of: {_names_text()}")
    if name not in FIXED_NAMES and strength_number(name) is None:
        if name.startswith(STRENGTH_PREFIX):
            raise AxisError(
                f"--{flag} {name[:40]!r}: the strength of a LoRA is written strengthN, where N is "
                "the position of the --lora from 1 (strength1 is the first)"
            )
        raise AxisError(f"--{flag}: unknown axis {name[:40]!r}. Use one of: {_names_text()}")
    if not rest:
        raise AxisError(f"--{flag} {name} has no values. Write them after the equals sign")
    values = tuple(rest.split(","))
    if "" in values:
        raise AxisError(
            f"--{flag} {name} has an empty value (two commas in a row, or one at the end). "
            "Remove the extra comma; a value with a comma in it is not supported"
        )
    if len(set(values)) != len(values):
        raise AxisError(
            f"--{flag} {name} lists the same value twice, which would make the same image "
            "twice. Give each value once"
        )
    return Axis(flag, name, values)


def cell_count(axes: Sequence[Axis]) -> int:
    return math.prod(len(axis.values) for axis in axes)


def _is_whole_number(value: str) -> bool:
    """An optional single minus and 1 to 20 ASCII digits (so `int()` never meets a huge text)."""
    digits = value[1:] if value.startswith("-") else value
    return digits.isascii() and digits.isdigit() and len(digits) <= MAX_INT_DIGITS


def _number(axis: Axis, value: str) -> int | float:
    """The number `value` stands for on `axis`; AxisError when it is not one."""
    if axis.name in INT_NAMES:
        if not _is_whole_number(value):
            raise AxisError(
                f"--{axis.flag} {axis.name}: {value[:40]!r} is not a whole number. Write whole "
                f"numbers like 1,2,3: an optional minus and at most {MAX_INT_DIGITS} digits"
            )
        return int(value)
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise AxisError(
            f"--{axis.flag} {axis.name}: {value[:40]!r} is not a number. "
            "Write numbers like 0.5,1 with a point as the decimal separator"
        )
    return number


def _check_numbers(axis: Axis) -> None:
    """Every value is a number, and no two are the same number (`01` is `1`, `4.0` is `4`)."""
    seen: dict[int | float, str] = {}
    for value in axis.values:
        number = _number(axis, value)
        if number in seen:
            raise AxisError(
                f"--{axis.flag} {axis.name}: {seen[number][:40]!r} and {value[:40]!r} are the "
                "same number, which would make the same image twice. Give each number once"
            )
        seen[number] = value


def _check_values(axis: Axis, facts: AxisFacts) -> None:
    numeric = (
        axis.name in (*INT_NAMES, *FLOAT_NAMES, "weight") or strength_number(axis.name) is not None
    )
    if numeric:
        _check_numbers(axis)
    if axis.name == "prompt" and axis.values[0] not in facts.prompt:
        raise AxisError(
            f"--{axis.flag} prompt: the first value {axis.values[0][:40]!r} is not in --prompt. "
            "It is the text that is searched and replaced by each value (the first value gives "
            "the prompt as written): write it as it appears in --prompt"
        )
    if axis.name == "model":
        for value in axis.values:
            if not value.endswith(MODEL_SUFFIX):
                raise AxisError(
                    f"--{axis.flag} model: {value[:80]!r} does not end in {MODEL_SUFFIX}, in "
                    "lowercase. Give checkpoint files"
                )


def _check_name(axis: Axis, facts: AxisFacts) -> None:
    number = strength_number(axis.name)
    if number is not None and number > facts.lora_count:
        raise AxisError(
            f"--{axis.flag} {axis.name}: the command has {facts.lora_count} --lora, so there is "
            f"no LoRA {number}. Add the --lora or use a lower number"
        )
    if axis.name in MERGE_NAMES and not facts.merging:
        raise AxisError(
            f"--{axis.flag} {axis.name} only makes sense with --merge. Use --merge A B instead of "
            "--model, or choose another axis"
        )
    if axis.name == "model" and facts.merging:
        raise AxisError(
            f"--{axis.flag} model changes the checkpoint and cannot be used with --merge. Use "
            "--model, or choose another axis"
        )
    if axis.name == "weight" and facts.weight_options:
        raise AxisError(
            f"--{axis.flag} weight sets the global weight of the merge, so "
            f"{facts.weight_options[0]} cannot be given too. Drop it"
        )
    refused = [o for o in facts.weight_options if o != "--preset"]
    if axis.name == "preset" and refused:
        raise AxisError(
            f"--{axis.flag} preset sets the weights of the merge, so {refused[0]} cannot be given "
            "too. Drop it"
        )


def check_axes(axes: Sequence[Axis], facts: AxisFacts) -> None:
    """AxisError for the first rule the axes break."""
    if [axis.flag for axis in axes] != list(AXIS_FLAGS[: len(axes)]) or not axes:
        raise AxisError(
            "grid needs at least one axis, and the axes are given in order: --x first, then --y, "
            "then --z (for example --x seed=1,2,3)"
        )
    names = [axis.name for axis in axes]
    for name in names:
        if names.count(name) > 1:
            raise AxisError(
                f"the axis {name} is given twice. Each axis changes something different: use "
                "one --x/--y/--z for it and put all its values there"
            )
    for axis in axes:
        _check_name(axis, facts)
        _check_values(axis, facts)
    total = cell_count(axes)
    if total > MAX_CELLS:
        raise AxisError(
            f"the grid would have {total} cells and the limit is {MAX_CELLS}. Give fewer "
            "values, or drop an axis (one run of the command makes at most that many images)"
        )
