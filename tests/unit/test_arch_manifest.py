"""Block manifests: where the blocks of an older generation land in a larger one."""

import pytest

from anima_merger.core.arch import (
    ArchitectureError,
    BlockManifest,
    CannotRemapDown,
    InvalidManifest,
    ManifestError,
    UnknownBlockCount,
    compose,
    manifest_between,
)

# Computed by hand from the two source manifests, independent of the code under test.
OLD_TO_52 = [
    0, 1, 4, 5, 8, 9, 12, 13, 16, 17, 20, 21, 24, 25, 26, 29, 30, 33, 34, 37, 38, 41, 42, 45, 46,
    49, 50, 51,
]  # fmt: skip
NEW_IN_52 = [
    2, 3, 6, 7, 10, 11, 14, 15, 18, 19, 22, 23, 27, 28, 31, 32, 35, 36, 39, 40, 43, 44, 47, 48,
]  # fmt: skip
OLD_TO_40 = [0, 1, 3, 4, 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 20, 22, 23, 25, 26, 28, 29, 31, 32]
OLD_TO_40 += [34, 35, 37, 38, 39]


def test_the_28_to_40_manifest_places_the_old_blocks() -> None:
    manifest = manifest_between(28, 40)
    assert (manifest.old_blocks, manifest.new_blocks) == (28, 40)
    assert [manifest.new_position(old) for old in range(28)] == OLD_TO_40
    assert manifest.inserted_blocks == (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36)
    assert manifest.source_of(2) == 1 and manifest.source_of(36) == 24
    assert manifest.source_of(0) is None


def test_28_to_52_matches_the_values_computed_by_hand() -> None:
    manifest = manifest_between(28, 52)
    assert [manifest.new_position(old) for old in range(28)] == OLD_TO_52
    assert list(manifest.inserted_blocks) == NEW_IN_52


def test_the_chain_is_followed_for_blocks_inserted_twice() -> None:
    manifest = manifest_between(28, 52)
    # 52-block 3 <- 40-block 2 <- 28-block 1
    assert manifest.source_of(3) == 1
    # 52-block 2 is the 40-block 2 (a 28 -> 40 insertion that stays in place)
    assert manifest.source_of(2) == 1
    # 52-block 7 <- 40-block 5 <- 28-block 3
    assert manifest.source_of(7) == 3
    assert all(0 <= manifest.source_of(new) < 28 for new in NEW_IN_52)  # type: ignore[operator]


def test_compose_of_the_two_steps_equals_the_direct_manifest() -> None:
    assert compose(manifest_between(28, 40), manifest_between(40, 52)) == manifest_between(28, 52)


def test_compose_needs_matching_block_counts() -> None:
    with pytest.raises(ManifestError, match="40"):
        compose(manifest_between(28, 40), manifest_between(28, 40))


@pytest.mark.parametrize(("old", "new"), [(28, 40), (40, 52), (28, 52)])
def test_old_blocks_keep_their_order_on_distinct_non_inserted_positions(old: int, new: int) -> None:
    manifest = manifest_between(old, new)
    positions = [manifest.new_position(block) for block in range(old)]
    assert positions == sorted(set(positions))
    assert not set(positions) & set(manifest.inserted_blocks)


@pytest.mark.parametrize(("old", "new"), [(28, 40), (40, 52), (28, 52), (28, 28), (52, 52)])
def test_old_and_inserted_positions_partition_the_new_range(old: int, new: int) -> None:
    manifest = manifest_between(old, new)
    positions = [manifest.new_position(block) for block in range(old)]
    both = sorted([*positions, *manifest.inserted_blocks])
    assert both == list(range(new))
    assert len(manifest.inserted_blocks) == new - old


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_equal_counts_give_the_identity(blocks: int) -> None:
    manifest = manifest_between(blocks, blocks)
    assert manifest.inserted_blocks == ()
    assert [manifest.new_position(b) for b in range(blocks)] == list(range(blocks))
    assert manifest.source_of(0) is None


@pytest.mark.parametrize(("old", "new"), [(52, 28), (52, 40), (40, 28)])
def test_going_down_is_refused_in_plain_words(old: int, new: int) -> None:
    with pytest.raises(CannotRemapDown) as caught:
        manifest_between(old, new)
    text = str(caught.value)
    assert f"{old}" in text and f"{new}" in text
    assert "cannot be remapped down" in text
    assert f"Use a model of the {old}-block generation or larger" in text
    assert isinstance(caught.value, ArchitectureError)


@pytest.mark.parametrize(("old", "new"), [(30, 40), (28, 41), (0, 0), (-1, 28), (60, 60)])
def test_unknown_counts_are_refused(old: int, new: int) -> None:
    with pytest.raises(UnknownBlockCount) as caught:
        manifest_between(old, new)
    assert "28, 40, 52" in str(caught.value)


def test_positions_outside_the_range_are_refused() -> None:
    manifest = manifest_between(28, 40)
    for bad in (-1, 28):
        with pytest.raises(ManifestError, match="old block"):
            manifest.new_position(bad)
    for bad in (-1, 40):
        with pytest.raises(ManifestError, match="new block"):
            manifest.source_of(bad)
    for bad in (-1, 40, 99):
        with pytest.raises(ManifestError, match="new block"):
            manifest.old_block_at(bad)
    for bad in (-1, 52, 99):
        with pytest.raises(ManifestError, match="new block"):
            manifest_between(28, 52).old_block_at(bad)


def test_a_manifest_is_immutable_and_comparable() -> None:
    manifest = manifest_between(28, 40)
    assert isinstance(manifest, BlockManifest)
    with pytest.raises(AttributeError):
        manifest.old_blocks = 3  # type: ignore[misc]
    assert manifest == manifest_between(28, 40)
    assert hash(manifest) == hash(manifest_between(28, 40))


# --- validity at creation ------------------------------------------------------------------


def test_a_valid_manifest_is_accepted_and_the_identity_has_no_insertions() -> None:
    manifest = BlockManifest(3, 5, ((1, 0), (4, 2)))
    assert manifest.inserted_blocks == (1, 4)
    assert BlockManifest(4, 4).insertions == ()
    assert BlockManifest.from_mapping(3, 5, {4: 2, 1: 0}) == manifest


@pytest.mark.parametrize(
    ("args", "fragment"),
    [
        ((0, 0, ()), "old_blocks"),
        ((-3, -3, ()), "old_blocks"),
        ((3, 0, ()), "new_blocks"),
        ((3, -1, ()), "new_blocks"),
        ((3, 5, ((9, 1), (0, 7))), "inside the new range"),
        ((3, 5, ((1, 0),)), "old_blocks plus the number of insertions"),
        ((3, 6, ((1, 0), (4, 2))), "old_blocks plus the number of insertions"),
        ((3, 5, ((1, 0), (1, 2))), "more than once"),
        ((3, 5, ((-1, 0), (4, 2))), "inside the new range"),
        ((3, 5, ((1, 0), (5, 2))), "inside the new range"),
        ((3, 5, ((1, -1), (4, 2))), "inside the old range"),
        ((3, 5, ((1, 3), (4, 2))), "inside the old range"),
        ((3, 5, ((1, 99), (4, 2))), "inside the old range"),
        ((True, 5, ((1, 0), (4, 2))), "whole numbers"),
        ((3, True, ()), "whole numbers"),
        ((3.0, 5, ((1, 0), (4, 2))), "whole numbers"),
        ((3, 5, ((True, 0), (4, 2))), "whole numbers"),
        ((3, 5, ((1, False), (4, 2))), "whole numbers"),
    ],
)
def test_an_invalid_manifest_is_refused_at_creation_in_plain_words(
    args: tuple[object, object, object], fragment: str
) -> None:
    with pytest.raises(InvalidManifest) as caught:
        BlockManifest(*args)  # type: ignore[arg-type]
    assert fragment in str(caught.value)
    assert isinstance(caught.value, ManifestError)


def test_from_mapping_refuses_an_invalid_manifest_too() -> None:
    with pytest.raises(InvalidManifest, match="inside the new range"):
        BlockManifest.from_mapping(3, 5, {9: 1, 0: 2})


@pytest.mark.parametrize(
    ("insertions", "fragment"),
    [({1: 0, 4: 2}, "sequence"), (None, "sequence"), ((5,), "pair"), (((1, 0, 9), (4, 2)), "pair")],
)
def test_insertions_that_are_not_pairs_are_refused(insertions: object, fragment: str) -> None:
    with pytest.raises(InvalidManifest, match=fragment):
        BlockManifest(3, 5, insertions)  # type: ignore[arg-type]
