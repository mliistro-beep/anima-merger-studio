"""The options that say how checkpoints are merged, shared by `merge` and `generate --merge`:
the method, the weights (a text, a preset or a random seed, with `--low` and `--high`) and the
way new blocks are filled. They have the same names and meanings in both commands.

Only argparse and the pure registries are imported: building a parser never loads torch.
`generate` leaves each default to None (an option it was not given must be told apart from one
that was given, to refuse these options without `--merge`); `merge` passes the real defaults.
"""

import argparse

from anima_merger.core.methods_registry import METHODS
from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.core.weights_presets import PRESETS

NEW_BLOCKS_MODES = ("keep_a", "from_source")
DEFAULT_METHOD = "weighted_sum"
DEFAULT_NEW_BLOCKS = "keep_a"
# the options of the merge that `generate` refuses without --merge: (destination, flag)
MERGE_ONLY_OPTIONS = (
    ("method", "--method"),
    ("weights", "--weights"),
    ("preset", "--preset"),
    ("random_seed", "--random-seed"),
    ("low", "--low"),
    ("high", "--high"),
    ("new_blocks", "--new-blocks"),
)


WEIGHTS_HELP = (
    "the weights as text, in the named form (global=0.5, blocks.0-13=0.2) or as a plain "
    "list; numbers use a point as the decimal separator"
)


def _random_seed(text: str) -> int:
    """A whole number that is not above the limit (a negative one is refused by the weights
    code, with its own explanation)."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text[:40]!r} is not a whole number. Use a whole number from 0 to {MAX_RANDOM_SEED}"
        ) from None
    if value > MAX_RANDOM_SEED:
        raise argparse.ArgumentTypeError(
            f"the seed is too big. Use a whole number from 0 to {MAX_RANDOM_SEED}"
        )
    return value


def add_method_and_weights(
    parser: argparse.ArgumentParser,
    *,
    method_default: str | None = DEFAULT_METHOD,
    weights_action: str | type[argparse.Action] = "store",
    weights_help: str = WEIGHTS_HELP,
) -> None:
    """`--method`, the three ways of giving weights (one of them), `--low` and `--high`.
    `generate` gives its own action and help for `--weights` (see `cli_generate_parser`)."""
    parser.add_argument(
        "--method",
        default=method_default,
        choices=list(METHODS),
        help=f"how the models are combined (default {DEFAULT_METHOD}); the list with the "
        "description and reliability of each is above",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--weights",
        action=weights_action,
        metavar="TEXT",
        help=weights_help,
    )
    source.add_argument(
        "--preset",
        choices=list(PRESETS),
        help="a shape of weights over the position of the blocks (listed above); --low and "
        "--high set its values",
    )
    source.add_argument(
        "--random-seed",
        type=_random_seed,
        metavar="N",
        help="reproducible random weights from this whole number, from 0 to "
        f"{MAX_RANDOM_SEED}; saved in the recipe",
    )
    parser.add_argument(
        "--low",
        type=float,
        metavar="X",
        help="with --preset or --random-seed: the lower value (default 0)",
    )
    parser.add_argument(
        "--high",
        type=float,
        metavar="X",
        help="with --preset or --random-seed: the upper value (default 1)",
    )


def add_new_blocks(
    parser: argparse.ArgumentParser, *, default: str | None = DEFAULT_NEW_BLOCKS
) -> None:
    parser.add_argument(
        "--new-blocks",
        default=default,
        choices=NEW_BLOCKS_MODES,
        help="what the blocks that only A has get: keep_a (default) keeps A's values; "
        "from_source blends them with the block they were copied from (unverified on Anima)",
    )
