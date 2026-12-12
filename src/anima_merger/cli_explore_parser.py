"""The options of `explore`: those of `generate --merge` (the merge, the prompt, the LoRAs and
the image values), the method and the bounds of the weights, how many merges to try and the
explore seed. Only argparse and the pure modules are imported, so building the parser (and
`--help`) never loads torch or pydantic.

The weights are not given: each cell draws its own (`--weights`, `--preset` and `--random-seed`
fix them, so they are refused with what to do instead). The rules that need no file are checked
here, with the same checks of `merge` (the methods and their number of models, the bounds as
weights); the files are read when the command runs.
"""

import argparse
from pathlib import Path

from anima_merger.cli_generate_parser import add_generate_options, check_base_args
from anima_merger.cli_merge_options import DEFAULT_METHOD
from anima_merger.core.methods_registry import METHODS
from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.core.weights_errors import InvalidWeightValue
from anima_merger.core.weights_presets import ordered_bounds
from anima_merger.preview.explore_seeds import (
    DEFAULT_COUNT,
    DEFAULT_HIGH,
    DEFAULT_LOW,
    fresh_explore_seed,
    weight_seeds,
)
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.runtime.paths import DEFAULT_IMAGES_HELP

_MIN_MODELS = 2
_PLACEHOLDER_SEED = 0  # stands for the seed each cell draws, for the checks of `merge`
# what fixes the weights: (destination, flag)
_FIXING_OPTIONS = (
    ("weights", "--weights"),
    ("preset", "--preset"),
    ("random_seed", "--random-seed"),
)
_FIXED = (
    "{flag} fixes the weights of the merge, and explore draws them at random (a different set for "
    "each cell), so it cannot be used here. To try your own weights use 'anima-merger generate "
    "--merge' (one image) or 'anima-merger grid' with a weight or preset axis; to try random "
    "ones, drop {flag}"
)
_ONE_MODEL = (
    "explore merges at least two checkpoints, and {given} was given. Write --merge A B (the "
    "checkpoints, in the order of their roles; A is the one whose blocks are kept)"
)


def _count(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text[:40]!r} is not a whole number. Use a whole number from 1 to {MAX_CELLS}"
        ) from None
    if not 1 <= value <= MAX_CELLS:
        raise argparse.ArgumentTypeError(
            f"--count {value} is outside the limits: use a number between 1 and {MAX_CELLS} (each "
            "merge loads the model again, so a large number takes hours)"
        )
    return value


def _explore_seed(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text[:40]!r} is not a whole number. Use a whole number from 0 to {MAX_RANDOM_SEED}"
        ) from None
    if value < 0:
        raise argparse.ArgumentTypeError(
            f"the explore seed is {value}: use a whole number of 0 or more (a negative seed would "
            "give the same merges as its positive twin)"
        )
    if value > MAX_RANDOM_SEED:
        raise argparse.ArgumentTypeError(
            f"the explore seed is too big. Use a whole number from 0 to {MAX_RANDOM_SEED}"
        )
    return value


def add_explore_options(parser: argparse.ArgumentParser) -> None:
    """The options of `generate --merge` (but `--model`, its `--out` and the weights), the
    method and bounds, the number of merges, the explore seed and the folder."""
    add_generate_options(parser, with_out=False, with_model=False, with_weights=False)
    parser.set_defaults(model=None)  # the checkpoints are always --merge
    parser.add_argument(
        "--method",
        default=DEFAULT_METHOD,
        choices=list(METHODS),
        help=f"how the models are combined (default {DEFAULT_METHOD}); the same methods as "
        "'anima-merger merge'",
    )
    parser.add_argument(
        "--low",
        type=float,
        metavar="X",
        help=f"the lowest weight a block can get (default {DEFAULT_LOW:g})",
    )
    parser.add_argument(
        "--high",
        type=float,
        metavar="X",
        help=f"the highest weight a block can get (default {DEFAULT_HIGH:g})",
    )
    for destination, flag in _FIXING_OPTIONS:  # accepted only to say what to do instead
        parser.add_argument(flag, dest=destination, help=argparse.SUPPRESS)
    parser.add_argument(
        "--count",
        type=_count,
        metavar="N",
        default=DEFAULT_COUNT,
        help=f"how many merges to try, one image each (default {DEFAULT_COUNT}, at most "
        f"{MAX_CELLS})",
    )
    parser.add_argument(
        "--explore-seed",
        type=_explore_seed,
        metavar="S",
        help="the seed the weight seeds of the merges come from: the same --explore-seed gives "
        "the same merges. Default: a new random one, which is printed so that the run can be "
        "repeated",
    )
    parser.add_argument(
        "--out",
        type=Path,
        metavar="DIR",
        help="the folder of the cells (new, or empty, or the folder of the same run, which is "
        "resumed with the same --explore-seed and the same --count, never extended: use a new "
        "--out for more merges). Default: a new folder explore_merge_MODEL_DATE-"
        "TIME in the folder of the images of the settings, else "
        f"{DEFAULT_IMAGES_HELP}. At most {MAX_CELLS} cells",
    )


def _refuse_fixed_weights(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    for destination, flag in _FIXING_OPTIONS:
        if getattr(args, destination) is not None:
            parser.error(_FIXED.format(flag=flag))


def _check_bounds(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """The bounds as `merge` reads them: weights, with the lower one not above the upper one."""
    args.low = DEFAULT_LOW if args.low is None else args.low
    args.high = DEFAULT_HIGH if args.high is None else args.high
    try:
        ordered_bounds(args.low, args.high)
    except InvalidWeightValue as error:
        parser.error(str(error))


def check_explore_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the options do not fit. Besides that it sets only the values
    derived from the options: `args.low`, `args.high`, `args.method` and `args.new_blocks` are
    filled in, `args.explore_seed` is a fresh seed when none was given, and `args.weight_seeds`
    are the seeds of the cells."""
    _refuse_fixed_weights(args, parser)
    if len(args.merge) < _MIN_MODELS:
        parser.error(_ONE_MODEL.format(given=len(args.merge)))
    _check_bounds(args, parser)
    # the checks of `merge` need the weights to be given: a copy gets the placeholder, not `args`
    checked = argparse.Namespace(**{**vars(args), "random_seed": _PLACEHOLDER_SEED})
    check_base_args(checked, parser)
    args.method, args.new_blocks = checked.method, checked.new_blocks  # the defaults of `merge`
    args.explore_seed = fresh_explore_seed() if args.explore_seed is None else args.explore_seed
    args.weight_seeds = weight_seeds(args.explore_seed, args.count)
