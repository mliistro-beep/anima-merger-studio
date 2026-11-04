"""The usage rules of `merge` that need more than one option, and the texts of their errors.

Only the pure method table is imported: this runs for every `merge` command, before anything is
read, and never loads torch. A usage error ends with exit code 2.
"""

import argparse

from anima_merger.core.methods_registry import METHODS
from anima_merger.core.weights_presets import PRESETS, Preset

# The automatic methods (`needs_weights` False in the method table) work out their own ratio per
# tensor, so the full automatic result, a global weight of 1, is their natural default.
DEFAULT_GLOBAL_WEIGHT = "global=1"

_WEIGHTS_HINT = (
    "the method {method} needs weights, and none were given: a silent default would be a "
    "guess. Give one of: --weights TEXT (for example --weights global=0.5, every block at "
    "half), --preset NAME (a shape over the blocks, see --help) or --random-seed N. "
    "Run 'anima-merger merge --help' for the details"
)


def preset_ignores_low(preset: Preset) -> bool:
    """True when every point of the curve is 1: the value is the upper bound everywhere, so the
    lower one changes nothing (`flat`). Read from the data, not from the name."""
    return all(value == 1.0 for _, value in preset.points)


def count_problem(method: str, given: int) -> str | None:
    """What is wrong with the number of models for `method`, or None when it is right."""
    info = METHODS[method]
    if given >= info.min_inputs and (info.variable_count or given == info.min_inputs):
        return None
    if info.variable_count:
        wanted = f"at least {info.min_inputs} models (the anchor A and two or more others)"
    else:
        wanted = f"exactly {info.min_inputs} models ({', '.join(info.roles)})"
    advice = "Add the missing models" if given < info.min_inputs else "Remove the extra models"
    return (
        f"the method {method} takes {wanted}, and {given} were given. {advice}, or choose "
        "another method"
    )


def check_merge_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when the options of `merge` do not fit together."""
    problem = count_problem(args.method, len(args.models))
    if problem is not None:
        parser.error(problem)
    given_weights = (args.weights, args.preset, args.random_seed)
    if all(value is None for value in given_weights) and METHODS[args.method].needs_weights:
        parser.error(_WEIGHTS_HINT.format(method=args.method))
    if (
        args.preset is None
        and args.random_seed is None
        and (args.low is not None or args.high is not None)
    ):
        parser.error("--low and --high only make sense together with --preset or --random-seed")
    if (
        args.preset is not None
        and args.low is not None
        and preset_ignores_low(PRESETS[args.preset])
    ):
        parser.error(
            f"the preset {args.preset} gives the same value everywhere, which is --high, so "
            "--low would change nothing. Use --high alone to set that value"
        )
