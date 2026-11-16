"""The seeds of `explore`: the weight seed of each cell comes from the explore seed.

`random.Random(explore_seed)`, never the global generator, gives `randrange(SEED_LIMIT)` one after
the other, and a value that came before is skipped. The same explore seed gives the same seeds;
asking for more cells keeps the first ones. The cell takes its seed as the random seed of its
merge (`explore_cells.py`), so the weights are those of `merge --random-seed N`. Standard library
only, so that building the command line never loads pydantic or torch.
"""

import random
import secrets

SEED_LIMIT = 1_000_000  # the weight seeds are short numbers that are easy to read and to type
EXPLORE_SEED_LIMIT = 1_000_000_000  # a fresh explore seed
DEFAULT_COUNT = 8
DEFAULT_LOW = 0.0  # the defaults of `random_weights` (a test compares them)
DEFAULT_HIGH = 1.0
LABEL_PREFIX = "wseed"


def weight_seeds(explore_seed: int, count: int) -> tuple[int, ...]:
    """`count` different seeds from 0 up to `SEED_LIMIT`, the same for the same `explore_seed`;
    ValueError when `count` is below 1 or more than there are seeds (it would never end)."""
    if not 1 <= count <= SEED_LIMIT:
        raise ValueError(f"count must be between 1 and {SEED_LIMIT}, not {count}")
    rng = random.Random(explore_seed)  # nosec B311 - reproducible exploration, not security
    seeds: list[int] = []
    while len(seeds) < count:
        seed = rng.randrange(SEED_LIMIT)
        if seed not in seeds:
            seeds.append(seed)
    return tuple(seeds)


def fresh_explore_seed() -> int:
    """A new explore seed, for a run that was not given one (it is printed, to repeat the run)."""
    return secrets.randbelow(EXPLORE_SEED_LIMIT)


def seed_label(seed: int) -> str:
    """The label of the cell of the weight seed `seed`, as the sheet shows it."""
    return f"{LABEL_PREFIX} {seed}"
