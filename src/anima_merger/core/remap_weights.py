"""Move block weights to a larger Anima generation, so every tensor keeps its weight.

`remap_weights` follows the manifest between the two generations (`core.arch.manifest`): an old
block takes its weight to its new number, and every inserted block takes the weight of the block
it is a copy of (single tensors too). The values are never changed, only where they sit, so the
weight of a tensor of the larger model equals the weight of the tensor it comes from; chaining
28 to 40 and 40 to 52 gives the same weights as 28 to 52. Where the weights come from is kept
(a single block stays a single block, a range stays a range, what followed the global weight
still does); a range whose blocks are no longer side by side is split in pieces, never widened.
The extra groups (x_embedder, t_embedder, llm_adapter, final_layer), the global weight and the
component factors are copied. Going down is CannotRemapDown. Pure, no torch.
"""

from dataclasses import replace

from anima_merger.core.arch import ArchProfile, BlockManifest, manifest_between
from anima_merger.core.remap_keys import destinations_of, origin_block
from anima_merger.core.weights import BlockRange, BlockWeights, block_groups


def remap_weights(weights: BlockWeights, target_profile: ArchProfile) -> BlockWeights:
    """The same weights for a model of `target_profile`, which has the same or more blocks."""
    manifest = manifest_between(weights.profile.block_count, target_profile.block_count)
    if manifest.old_blocks == manifest.new_blocks:
        return replace(weights, profile=target_profile)
    singles, ranges = _blocks(weights, manifest, target_profile)
    where = destinations_of(manifest)
    tensors = [(dest, value) for key, value in weights.tensors for dest in where.get(key, (key,))]
    return BlockWeights(
        target_profile,
        global_weight=weights.global_weight,
        ranges=ranges,
        blocks=singles,
        components=weights.components,
        tensors=tuple(tensors),
    )


def _blocks(
    weights: BlockWeights, manifest: BlockManifest, target_profile: ArchProfile
) -> tuple[tuple[tuple[str, float], ...], tuple[BlockRange, ...]]:
    """The single-block entries and the ranges of the larger model."""
    old_names = tuple(block_groups(weights.profile))
    new_names = tuple(block_groups(target_profile))
    explicit = dict(weights.blocks)
    singles = [(name, value) for name, value in explicit.items() if name not in old_names]
    members: dict[int, list[int]] = {}  # range number -> new blocks that take its value
    for new in range(manifest.new_blocks):
        origin = origin_block(manifest, new)
        if old_names[origin] in explicit:
            singles.append((new_names[new], explicit[old_names[origin]]))
            continue
        for number, item in enumerate(weights.ranges):
            if item.first <= origin <= item.last:
                members.setdefault(number, []).append(new)
    pieces = [
        BlockRange(first, last, weights.ranges[number].value)
        for number, blocks in members.items()
        for first, last in _runs(blocks)
    ]
    return tuple(singles), tuple(pieces)


def _runs(blocks: list[int]) -> list[tuple[int, int]]:
    """Consecutive blocks (given in increasing order) as (first, last) pairs."""
    runs: list[tuple[int, int]] = []
    for block in blocks:
        if runs and runs[-1][1] == block - 1:
            runs[-1] = (runs[-1][0], block)
        else:
            runs.append((block, block))
    return runs
