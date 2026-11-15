"""The options of `grid`: those of `generate` and the axes. Only argparse and the pure registries
are imported, so building the parser (and `--help`) never loads torch or pydantic.

The rules that need no file are checked here (`preview/grid_axes.py` and the methods of the
merge); the values are checked against the limits of the request, and the models against their
files, when the command runs.
"""

import argparse
from pathlib import Path

from anima_merger.cli_generate_parser import add_generate_options, check_base_args
from anima_merger.cli_lora_groups import GROUPS_DEST
from anima_merger.cli_merge_usage import count_problem
from anima_merger.core.methods_registry import METHODS
from anima_merger.preview.grid_axes import (
    AXIS_FLAGS,
    MAX_CELLS,
    MAX_QUEUE_LINES,
    Axis,
    AxisError,
    AxisFacts,
    check_axes,
    parse_axis,
)

_WEIGHT_OPTIONS = (
    ("weights", "--weights"),
    ("preset", "--preset"),
    ("random_seed", "--random-seed"),
)
_WEIGHTS_FROM_AXIS = ("weight", "preset")
_PLACEHOLDER_WEIGHTS = "global=1"  # stands for the weights an axis gives, for the checks of merge
_WITH_QUEUE = ("command", "queue", "check", "no_hash")  # what may be given with --queue
_NEEDS_MODEL_AND_PROMPT = (
    "grid needs --model CKPT (or --merge A B) and --prompt TEXT, or --queue FILE to run the "
    "grids written in a file"
)
_NEEDS_WEIGHTS = (
    "the method {method} needs weights, and none were given: a silent default would be a "
    "guess. Give --weights TEXT, --preset NAME or --random-seed N, or use a weight or preset axis"
)


def add_grid_options(parser: argparse.ArgumentParser, *, with_queue: bool = True) -> None:
    """The options of `generate` (but its `--out`), the axes and the folder of the grid, and
    `--queue` (the lines of a queue file are parsed without it, and need the model and the
    prompt)."""
    add_generate_options(parser, with_out=False, required=not with_queue)
    ordinal = {"x": "first", "y": "second", "z": "third"}
    for flag in AXIS_FLAGS:
        parser.add_argument(
            f"--{flag}",
            metavar="NAME=V1,V2",
            help=f"the {ordinal[flag]} axis: NAME=VALUE1,VALUE2,... (the names are listed above; "
            "a value cannot hold a comma)" + ("; at least --x is needed" if flag == "x" else ""),
        )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="the folder of the grid (new, or empty, or the folder of the same grid, which is "
        "resumed). Default: a new folder grid_MODEL_DATE-TIME in the folder of the images of the "
        f"settings, else in the 'generated' folder of the data folder. At most {MAX_CELLS} cells",
    )
    if with_queue:
        parser.add_argument(
            "--queue",
            type=Path,
            nargs="+",
            metavar="FILE",
            help="instead of one grid: the file(s) that hold one grid per line (the options of "
            f"this command without the words 'anima-merger grid', and every line with --out), "
            f"at most {MAX_QUEUE_LINES} grids. Only --check and --no-hash can be given with it. "
            "See the text above for the format",
        )


def _given_weight_options(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(flag for name, flag in _WEIGHT_OPTIONS if getattr(args, name) is not None)


def _parsed_axes(args: argparse.Namespace, parser: argparse.ArgumentParser) -> tuple[Axis, ...]:
    try:
        return tuple(
            parse_axis(flag, getattr(args, flag))
            for flag in AXIS_FLAGS
            if getattr(args, flag) is not None
        )
    except AxisError as error:
        parser.error(str(error))


def _check_methods(
    axes: tuple[Axis, ...], args: argparse.Namespace, parser: argparse.ArgumentParser
) -> None:
    """The values of a method axis are methods that take the models given, and have weights."""
    gives_weights = bool(_given_weight_options(args)) or any(
        axis.name in _WEIGHTS_FROM_AXIS for axis in axes
    )
    for axis in (axis for axis in axes if axis.name == "method"):
        for method in axis.values:
            if method not in METHODS:
                parser.error(
                    f"--{axis.flag} method: unknown method {method[:40]!r}. Use one of: "
                    f"{', '.join(METHODS)}"
                )
            problem = count_problem(method, len(args.merge))
            if problem is not None:
                parser.error(problem)
            if METHODS[method].needs_weights and not gives_weights:
                parser.error(_NEEDS_WEIGHTS.format(method=method))


def _check_queue_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Only `--check` and `--no-hash` may be given with `--queue`: the grids are in its files."""
    for action in parser._actions:
        dest = action.dest
        if dest in _WITH_QUEUE or not hasattr(args, dest):
            continue
        if getattr(args, dest) != parser.get_default(dest):
            parser.error(
                f"{action.option_strings[0]} cannot be given with --queue: only --check and "
                "--no-hash can. Put the other options in the lines of the queue file"
            )


def check_grid_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the base options or the axes do not fit; the checked axes
    are left in `args.axes`. With `--queue` only the options that go with it are checked."""
    if getattr(args, "queue", None) is not None:
        _check_queue_args(args, parser)
        return
    if args.prompt is None or (args.model is None and args.merge is None):
        parser.error(_NEEDS_MODEL_AND_PROMPT)
    axes = _parsed_axes(args, parser)
    options = _given_weight_options(args)
    from_axis = not options and any(axis.name in _WEIGHTS_FROM_AXIS for axis in axes)
    if from_axis:  # the weights the merge needs come from the axis
        args.weights = _PLACEHOLDER_WEIGHTS
    try:
        check_base_args(args, parser)
    finally:
        if from_axis:
            args.weights = None
    facts = AxisFacts(
        args.prompt, len(getattr(args, GROUPS_DEST) or ()), args.merge is not None, options
    )
    try:
        check_axes(axes, facts)
    except AxisError as error:
        parser.error(str(error))
    if args.merge is not None:
        _check_methods(axes, args, parser)
    args.axes = axes
