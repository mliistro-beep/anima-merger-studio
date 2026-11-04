"""The results of `compare_checkpoints`: frozen, plain data, no torch."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DistanceStats:
    """How far apart the compared tensors of A and B are, as one number each.

    All sums are made in float64. `relative` is `delta_norm / a_norm` and `cosine` is the cosine
    of the angle between the values of A and B taken together as one vector; each is None when
    it is undefined (a norm of 0). `identical` counts the tensors with the same dtype and the
    same bits in A and B.
    """

    tensors: int
    parameters: int
    identical: int
    delta_norm: float
    a_norm: float
    b_norm: float
    relative: float | None
    cosine: float | None


@dataclass(frozen=True)
class ComponentDistance:
    component: str
    stats: DistanceStats


@dataclass(frozen=True)
class BlockDistance:
    """One main block in A's numbering. `source_block` is the block of B it was compared with
    (None for a block that only A has); `stats` is None when nothing of it could be compared."""

    block: int
    source_block: int | None
    stats: DistanceStats | None
    components: tuple[ComponentDistance, ...]


@dataclass(frozen=True)
class GroupDistance:
    group: str
    stats: DistanceStats


@dataclass(frozen=True)
class UnmatchedGroup:
    """Tensors that were not compared, counted by side, group and reason (see
    `core.analyze_compare` for the reasons)."""

    side: str  # "A" or "B": the model the tensors belong to
    group: str
    reason: str
    tensors: int
    parameters: int


@dataclass(frozen=True)
class Comparison:
    """A against B. `swapped` is True when the files were given smaller first and were put in
    the order the other commands use (the larger model is A): `name_a` is then the second file."""

    name_a: str
    name_b: str
    generation_a: str
    generation_b: str
    blocks_a: int
    blocks_b: int
    swapped: bool
    main_blocks: DistanceStats | None
    extras: DistanceStats | None
    blocks: tuple[BlockDistance, ...]
    components: tuple[ComponentDistance, ...]
    groups: tuple[GroupDistance, ...]
    unmatched: tuple[UnmatchedGroup, ...]
