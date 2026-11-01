"""Block manifests: where the blocks of one Anima generation land in a larger one.

Larger generations were made from smaller ones by inserting new blocks between the old ones
(the old blocks keep their order); each inserted block starts as a copy of a block of the
smaller generation. A `BlockManifest` says which positions of the larger generation are
inserted and which old block each one copies. It is plain frozen data, used to remap files
between generations (F8) and to explain how they relate.

The numbers of the known steps live in data files (`manifests/anima_<old>_to_<new>.json`,
loaded and validated by manifest_files.py, which imports pydantic only when first needed so that
`inspect` stays fast). `manifest_between` gives the manifest for any pair of known generations
by composing the steps, and `compose` chains two manifests: the source of every inserted block
is always written in the numbering of the first manifest's old blocks, following the chain.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from typing import TypeGuard

from anima_merger.core.arch.errors import (
    CannotRemapDown,
    InvalidManifest,
    ManifestError,
    UnknownBlockCount,
)
from anima_merger.core.arch.profile import GENERATIONS


def _whole(value: object) -> TypeGuard[int]:
    """True for an int that is not a bool (True and False are not block numbers)."""
    return isinstance(value, int) and not isinstance(value, bool)


def validate_manifest(old_blocks: object, new_blocks: object, insertions: object) -> None:
    """Raise InvalidManifest, in plain words, unless the numbers describe a real manifest.

    The one place where the rules live: `BlockManifest` calls it at creation, and the data
    files are checked by it after their shape (manifest_files.py). Rules: both counts are whole
    numbers of 1 or more, `new_blocks == old_blocks + len(insertions)`, every inserted position
    is whole, unique and in [0, new_blocks), every source is whole and in [0, old_blocks).
    """
    if not _whole(old_blocks) or not _whole(new_blocks):
        raise InvalidManifest(
            f"old_blocks and new_blocks must be whole numbers, not {old_blocks!r} and "
            f"{new_blocks!r}. Give the block counts of two generations"
        )
    for name, count in (("old_blocks", old_blocks), ("new_blocks", new_blocks)):
        if count < 1:
            raise InvalidManifest(f"{name} must be 1 or more, not {count}. Use a real block count")
    pairs = _pairs(insertions)
    if new_blocks != old_blocks + len(pairs):
        raise InvalidManifest(
            "new_blocks must be old_blocks plus the number of insertions "
            f"({old_blocks} + {len(pairs)} is not {new_blocks}). Fix the counts or the insertions"
        )
    positions = [new for new, _ in pairs]
    if any(not 0 <= new < new_blocks for new in positions):
        raise InvalidManifest(
            f"every inserted block must be inside the new range 0-{new_blocks - 1}. "
            "Use positions of the larger generation"
        )
    if len(set(positions)) != len(positions):
        raise InvalidManifest(
            "a block is inserted more than once. Give each inserted position only one source"
        )
    if any(not 0 <= source < old_blocks for _, source in pairs):
        raise InvalidManifest(
            f"every source block must be inside the old range 0-{old_blocks - 1}. "
            "Use blocks of the smaller generation"
        )


def _pairs(insertions: object) -> list[tuple[int, int]]:
    """The insertions as (new, source) int pairs; InvalidManifest if they are anything else."""
    pairs: list[tuple[int, int]] = []
    items = insertions if isinstance(insertions, tuple | list) else None
    if items is None:
        raise InvalidManifest(
            "the insertions must be a sequence of (new block, source block) pairs. "
            "Use BlockManifest.from_mapping for a mapping"
        )
    for item in items:
        if not (isinstance(item, tuple | list) and len(item) == 2):
            raise InvalidManifest(
                f"each insertion must be a (new block, source block) pair, not {item!r}"
            )
        new, source = item
        if not _whole(new) or not _whole(source):
            raise InvalidManifest(
                f"insertion {item!r} must hold whole numbers. Use block numbers, not other values"
            )
        pairs.append((new, source))
    return pairs


@dataclass(frozen=True)
class BlockManifest:
    """How `old_blocks` blocks became `new_blocks` blocks.

    The numbers are checked at creation (`validate_manifest`): InvalidManifest otherwise.

    `insertions` is a tuple of (new block, source block) pairs sorted by new block: the
    positions of the new numbering that are inserted, with the old block each one copies. The
    old blocks sit on the other positions, in order. Use `new_position` and `source_of`.
    """

    old_blocks: int
    new_blocks: int
    insertions: tuple[tuple[int, int], ...] = ()

    def __post_init__(self) -> None:
        validate_manifest(self.old_blocks, self.new_blocks, self.insertions)

    @classmethod
    def from_mapping(
        cls, old_blocks: int, new_blocks: int, insertions: Mapping[int, int]
    ) -> "BlockManifest":
        """A manifest from `new block -> source block`; the pairs are sorted by new block."""
        return cls(old_blocks, new_blocks, tuple(sorted(insertions.items())))

    @property
    def inserted_blocks(self) -> tuple[int, ...]:
        """The positions of the new numbering that are inserted, in order."""
        return tuple(new for new, _ in self.insertions)

    def new_position(self, old_block: int) -> int:
        """Where an old block lands in the new numbering."""
        if not 0 <= old_block < self.old_blocks:
            raise ManifestError(
                f"old block {old_block} does not exist: this manifest starts from "
                f"{self.old_blocks} blocks (0 to {self.old_blocks - 1}). "
                "Use a block number inside that range"
            )
        return self._old_positions()[old_block]

    def source_of(self, new_block: int) -> int | None:
        """The old block that an inserted block copies; None if `new_block` is an old block."""
        self._check_new_block(new_block)
        return dict(self.insertions).get(new_block)

    def _check_new_block(self, new_block: int) -> None:
        if not 0 <= new_block < self.new_blocks:
            raise ManifestError(
                f"new block {new_block} does not exist: this manifest ends with "
                f"{self.new_blocks} blocks (0 to {self.new_blocks - 1}). "
                "Use a block number inside that range"
            )

    def old_block_at(self, new_block: int) -> int | None:
        """The old block that sits at this new position; None if the position is inserted."""
        self._check_new_block(new_block)
        positions = self._old_positions()
        return positions.index(new_block) if new_block in positions else None

    def _old_positions(self) -> tuple[int, ...]:
        inserted = set(self.inserted_blocks)
        return tuple(pos for pos in range(self.new_blocks) if pos not in inserted)


def _source_in_first(first: BlockManifest, block: int) -> int:
    """A block of the middle numbering, as a block of `first`'s old numbering."""
    old = first.old_block_at(block)
    # A position of a valid manifest is an old block or an inserted one with a source.
    return dict(first.insertions)[block] if old is None else old


def compose(first: BlockManifest, second: BlockManifest) -> BlockManifest:
    """The manifest of doing `first`, then `second` (`first.new_blocks == second.old_blocks`).

    The sources are expressed in the old numbering of `first`: a block that `second` copied
    from a block that `first` had inserted is traced back to the block `first` copied it from.
    """
    if first.new_blocks != second.old_blocks:
        raise ManifestError(
            f"these manifests cannot be chained: the first ends with {first.new_blocks} blocks "
            f"and the second starts from {second.old_blocks}. Chain steps of consecutive "
            "generations"
        )
    sources: dict[int, int] = {}
    for new, middle in second.insertions:
        sources[new] = _source_in_first(first, middle)
    for middle, source in first.insertions:
        sources[second.new_position(middle)] = source
    return BlockManifest.from_mapping(first.old_blocks, second.new_blocks, sources)


@cache
def _step(old_blocks: int, new_blocks: int) -> BlockManifest:
    from anima_merger.core.arch.manifest_files import load_step  # lazy: imports pydantic

    return load_step(old_blocks, new_blocks)


def _known_counts() -> str:
    return ", ".join(str(blocks) for blocks in GENERATIONS)


@cache
def manifest_between(old_blocks: int, new_blocks: int) -> BlockManifest:
    """The manifest from a known generation to the same or a larger known one.

    Equal counts give the identity. Going down raises CannotRemapDown, an unknown count raises
    UnknownBlockCount.
    """
    for count in (old_blocks, new_blocks):
        if count not in GENERATIONS:
            raise UnknownBlockCount(
                f"{count} blocks matches no known Anima generation ({_known_counts()} blocks). "
                "Use a standard Anima model"
            )
    if new_blocks < old_blocks:
        raise CannotRemapDown(
            f"a file made for {old_blocks} blocks cannot be remapped down to {new_blocks} blocks. "
            f"Use a model of the {old_blocks}-block generation or larger"
        )
    counts = sorted(GENERATIONS)
    chain = [c for c in counts if old_blocks <= c <= new_blocks]
    result = BlockManifest(old_blocks, old_blocks)
    for low, high in zip(chain, chain[1:], strict=False):
        result = compose(result, _step(low, high))
    return result
