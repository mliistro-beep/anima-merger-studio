"""Where the main-block keys of one Anima generation land in a larger one.

The key of a tensor of block N is the template of the layout (`layout.MAIN_BLOCK`, the one the
profiles are built from) with N filled in. So the keys of a larger generation come from the
manifest and the templates alone; no key is written by hand and no key is parsed.

An old block keeps its tensors under its new number; an inserted block is a copy of an old one
(`BlockManifest.source_of`). Pure data, no torch.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

from anima_merger.core.arch import BlockManifest
from anima_merger.core.arch.layout import MAIN_BLOCK


@dataclass(frozen=True)
class BlockKeyPair:
    """One canonical block key of the larger generation and the smaller one it comes from."""

    dest: str  # canonical key in the larger generation
    source: str  # canonical key in the smaller generation (the copied block's, if inserted)
    inserted: bool  # True when `dest` is in a block inserted by the manifest


def origin_block(manifest: BlockManifest, new_block: int) -> int:
    """The block of the smaller generation that `new_block` is, or is a copy of."""
    old = manifest.old_block_at(new_block)
    # A valid manifest gives every position an old block or a source (`BlockManifest` checks it).
    return dict(manifest.insertions)[new_block] if old is None else old


@cache
def block_key_pairs(manifest: BlockManifest) -> tuple[BlockKeyPair, ...]:
    """Every main-block key of the larger generation, in the layout order of each block."""
    pairs: list[BlockKeyPair] = []
    for new in range(manifest.new_blocks):
        inserted = manifest.old_block_at(new) is None
        origin = origin_block(manifest, new)
        for template in MAIN_BLOCK:
            pairs.append(
                BlockKeyPair(template.path.format(n=new), template.path.format(n=origin), inserted)
            )
    return tuple(pairs)


@cache
def destinations_of(manifest: BlockManifest) -> Mapping[str, tuple[str, ...]]:
    """For each key of the smaller generation: its new key first, then the copies of it."""
    found: dict[str, list[str]] = {}
    for pair in sorted(block_key_pairs(manifest), key=lambda p: p.inserted):
        found.setdefault(pair.source, []).append(pair.dest)
    return MappingProxyType({source: tuple(dests) for source, dests in found.items()})
