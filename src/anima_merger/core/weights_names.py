"""Names and values shared by the block weights: groups of a profile, the limit of a weight."""

import math
from collections.abc import Mapping
from functools import cache
from types import MappingProxyType
from typing import Final

from anima_merger.core.arch import ArchProfile
from anima_merger.core.io import short_text
from anima_merger.core.weights_errors import InvalidWeightValue

MAX_WEIGHT: Final = 10.0


@cache
def block_groups(profile: ArchProfile) -> Mapping[str, int]:
    """Group name -> block index of the main blocks of a profile, in block order."""
    return MappingProxyType(
        {spec.group: spec.block for spec in profile.tensors.values() if spec.block is not None}
    )


def extra_groups(profile: ArchProfile) -> tuple[str, ...]:
    """The groups of `block_order` that are not main blocks, in slider order."""
    blocks = block_groups(profile)
    return tuple(name for name in profile.block_order if name not in blocks)


def group_help(profile: ArchProfile) -> str:
    """What names a block or group can have in this profile, for messages."""
    count = profile.block_count
    return (
        f"this model has {count} blocks, numbered 0 to {count - 1}, and the groups "
        f"{', '.join(extra_groups(profile))}"
    )


def check_value(value: object, where: str) -> float:
    """The value as a float, or InvalidWeightValue unless it is a finite number within limits."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidWeightValue(
            f"the weight for {where} is {short_text(value)}, which is not a number. "
            "Use a number such as 0.5, with a point as the decimal separator"
        )
    # Compared before any conversion: a huge int must not overflow a float.
    if (isinstance(value, float) and not math.isfinite(value)) or abs(value) > MAX_WEIGHT:
        raise InvalidWeightValue(
            f"the weight for {where} is {short_text(value)}, which is not a finite number "
            f"between -{MAX_WEIGHT:g} and {MAX_WEIGHT:g}: it is almost surely a typo. "
            "Use a value such as 0.5"
        )
    return float(value)
