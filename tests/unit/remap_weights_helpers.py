"""Helpers of the remap_weights tests: an oracle of where each tensor's weight must come from."""

import re
from collections.abc import Iterator

from anima_merger.core.arch import ArchProfile, manifest_between
from anima_merger.core.weights import BlockWeights
from tests.unit.weights_helpers import profile_of

_MAIN = re.compile(r"^blocks\.(\d+)\.")


def origin_key(key: str, old_blocks: int, new_blocks: int) -> str:
    """The key of the smaller generation whose weight `key` must get (written with a regex on
    purpose: the tests share no code with the implementation). Only main blocks move."""
    found = _MAIN.match(key)
    if found is None:
        return key
    manifest = manifest_between(old_blocks, new_blocks)
    new = int(found.group(1))
    old = manifest.old_block_at(new)
    origin = manifest.source_of(new) if old is None else old
    return f"blocks.{origin}." + key[found.end() :]


def blended_keys(profile: ArchProfile) -> Iterator[str]:
    """The canonical keys of a profile that are blended (copied ones have no weight)."""
    probe = BlockWeights(profile)
    return (key for key in profile.tensors if not probe.is_copied(key))


def resolved(weights: BlockWeights) -> dict[str, float | None]:
    """The weight of every key of the profile (None for the copied ones)."""
    return {key: weights.weight_for(key) for key in weights.profile.tensors}


__all__ = ["blended_keys", "origin_key", "profile_of", "resolved"]
