"""The weights of a merge made from the options of the command line.

`merge` and `generate --merge` read the same three ways of giving weights (a text, a preset, a
random seed) with the optional bounds `low` and `high`. One function builds them, so the two
commands cannot drift apart. The preset wins over the seed, as the usage rules never allow both.
"""

from typing import Final

from anima_merger.core.arch import ArchProfile
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_presets import preset_weights, random_weights
from anima_merger.core.weights_text import parse_weights

# The automatic methods (`needs_weights` False in the method table) work out their own ratio per
# tensor, so the full automatic result, a global weight of 1, is their natural default.
DEFAULT_GLOBAL_WEIGHT: Final = "global=1"


def _bounds(low: float | None, high: float | None) -> dict[str, float]:
    """`low` and `high` as given; what is missing is left to the defaults of the core (0 and 1)."""
    given = {"low": low, "high": high}
    return {name: value for name, value in given.items() if value is not None}


def build_weights(
    profile: ArchProfile,
    *,
    weights: str | None = None,
    preset: str | None = None,
    random_seed: int | None = None,
    low: float | None = None,
    high: float | None = None,
) -> BlockWeights:
    """The weights for `profile`; the errors of the weights module go on."""
    if preset is not None:
        return preset_weights(profile, preset, **_bounds(low, high))
    if random_seed is not None:
        return random_weights(profile, random_seed, **_bounds(low, high))
    return parse_weights(profile, DEFAULT_GLOBAL_WEIGHT if weights is None else weights)
