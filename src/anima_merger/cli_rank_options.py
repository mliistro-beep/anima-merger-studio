"""The rank rule options shared by `lora-resize` and `lora-merge --mode svd`.

`--rank-method` and `--rank-param` (the rank itself, `--rank`, is added by each command, with
its own help). Only argparse and light modules are imported: building these options never loads
torch or pydantic. The names of the methods and the range of each parameter are written here
because the core enum lives in a module that needs pydantic; a unit test checks that they match
the core. A usage error ends with exit code 2 and says what to do.
"""

import argparse
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Final

from anima_merger.core.lora_format import MAX_LORA_RANK

if TYPE_CHECKING:
    from anima_merger.core.lora_rank_rules import RankRule

FIXED_METHOD: Final = "fixed"
DYNAMIC_METHODS: Final = ("sv_ratio", "sv_cumulative", "sv_fro", "sv_knee")
RANK_METHODS: Final = (FIXED_METHOD, *DYNAMIC_METHODS)

# method -> (what the parameter must be, test); the same ranges as core.lora_rank_rules
RANK_PARAM_RANGES: Final[dict[str, tuple[str, Callable[[float], bool]]]] = {
    "sv_ratio": ("above 1", lambda p: p > 1.0),
    "sv_cumulative": ("above 0 and at most 1", lambda p: 0.0 < p <= 1.0),
    "sv_fro": ("above 0 and at most 1", lambda p: 0.0 < p <= 1.0),
    "sv_knee": ("above 0", lambda p: p > 0.0),
}
_EXAMPLES: Final = {"sv_ratio": "2", "sv_cumulative": "0.95", "sv_fro": "0.95", "sv_knee": "1"}


def rank_value(text: str) -> int:
    """argparse type of `--rank`: a whole number from 1 to MAX_LORA_RANK."""
    try:
        value = int(text)
    except ValueError:
        value = 0
    if not 1 <= value <= MAX_LORA_RANK:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a rank a LoRA can hold. Use a whole number from 1 to "
            f"{MAX_LORA_RANK}, for example 32"
        )
    return value


def finite_param(text: str) -> float:
    """argparse type of `--rank-param`: a finite number (a point is the decimal separator)."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a finite number. Use a number such as 0.95 or 2 (a point is the "
            "decimal separator)"
        )
    return value


def _allowed_method(methods: Sequence[str], advice: str) -> Callable[[str], str]:
    """argparse type of `--rank-method` for a command that allows only some methods."""

    def convert(text: str) -> str:
        if text in RANK_METHODS and text not in methods:
            raise argparse.ArgumentTypeError(f"{text!r} cannot be used here. {advice}".rstrip())
        return text

    return convert


def add_rank_rule_options(
    parser: argparse.ArgumentParser,
    method_help: str,
    methods: Sequence[str] = RANK_METHODS,
    refused_advice: str = "",
) -> None:
    """Add `--rank-method` and `--rank-param`; `method_help` says what the default is.

    `methods` are the methods the command allows (all by default). A known method that is not
    allowed is refused with `refused_advice`, which says what to do instead.
    """
    restricted = tuple(methods) != RANK_METHODS
    parser.add_argument(
        "--rank-method",
        type=_allowed_method(methods, refused_advice) if restricted else str,
        choices=tuple(methods),
        metavar="|".join(methods),
        help=method_help,
    )
    parser.add_argument(
        "--rank-param",
        type=finite_param,
        metavar="X",
        help="the number the method needs: sv_ratio above 1, sv_cumulative and sv_fro above 0 "
        "and at most 1 (0.95 is the usual), sv_knee above 0 (1 is the standard knee). Not "
        "allowed with fixed",
    )


def method_of(args: argparse.Namespace) -> str:
    """The method given, `fixed` when none was."""
    return FIXED_METHOD if args.rank_method is None else str(args.rank_method)


def check_rank_param(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Exit with a usage error when `--rank-param` does not fit the method."""
    method, param = method_of(args), args.rank_param
    if method == FIXED_METHOD:
        if param is not None:
            parser.error(
                "--rank-param only applies to the methods that follow the singular values. "
                f"Remove it, or add --rank-method with one of: {', '.join(DYNAMIC_METHODS)} "
                "(for example --rank-method sv_fro --rank-param 0.95)"
            )
        return
    wanted, test = RANK_PARAM_RANGES[method]
    if param is None:
        parser.error(
            f"--rank-method {method} needs --rank-param X, a number {wanted} (for example "
            f"--rank-param {_EXAMPLES[method]}). Add it, or use --rank-method fixed with --rank N"
        )
    if not test(param):
        parser.error(
            f"--rank-param {param:g} is not valid for {method}: it must be {wanted}. Choose a "
            f"number that is {wanted}, for example {_EXAMPLES[method]}"
        )


def rank_rule_for(args: argparse.Namespace, max_rank: int) -> "RankRule":
    """The `RankRule` of the command line: the method and parameter given (fixed when none),
    with `max_rank` as the rank (fixed) or the most a module may get. The core is imported here,
    not at the top, so that building the parsers never loads pydantic."""
    from anima_merger.core.lora_rank_rules import RankMethod, RankRule

    return RankRule(RankMethod(method_of(args)), args.rank_param, max_rank)
