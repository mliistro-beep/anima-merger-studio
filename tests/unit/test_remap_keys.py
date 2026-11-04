"""M1.7: the canonical block keys of a larger generation and where each one comes from."""

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile, manifest_between
from anima_merger.core.remap_keys import block_key_pairs, destinations_of

STEPS = [(28, 28), (28, 40), (28, 52), (40, 40), (40, 52), (52, 52)]


def test_an_old_block_key_moves_with_its_block() -> None:
    pairs = block_key_pairs(manifest_between(28, 40))
    moved = {p.source: p.dest for p in pairs if not p.inserted}
    assert moved["blocks.2.mlp.layer1.weight"] == "blocks.3.mlp.layer1.weight"
    assert moved["blocks.0.self_attn.q_proj.weight"] == "blocks.0.self_attn.q_proj.weight"


def test_an_inserted_block_key_names_the_key_it_is_copied_from() -> None:
    pairs = block_key_pairs(manifest_between(28, 40))
    inserted = {p.dest: p.source for p in pairs if p.inserted}
    assert inserted["blocks.2.mlp.layer1.weight"] == "blocks.1.mlp.layer1.weight"
    assert inserted["blocks.36.cross_attn.q_norm.weight"] == "blocks.24.cross_attn.q_norm.weight"


@pytest.mark.parametrize(("old", "new"), STEPS)
def test_the_destinations_are_exactly_the_block_keys_of_the_larger_profile(
    old: int, new: int
) -> None:
    pairs = block_key_pairs(manifest_between(old, new))
    profile = build_profile(GENERATIONS[new])
    expected = [key for key, spec in profile.tensors.items() if spec.block is not None]
    assert sorted(p.dest for p in pairs) == sorted(expected)
    assert len({p.dest for p in pairs}) == len(pairs)


@pytest.mark.parametrize(("old", "new"), STEPS)
def test_the_sources_are_block_keys_of_the_smaller_profile(old: int, new: int) -> None:
    pairs = block_key_pairs(manifest_between(old, new))
    smaller = build_profile(GENERATIONS[old])
    assert {p.source for p in pairs} == {
        key for key, spec in smaller.tensors.items() if spec.block is not None
    }


def test_destinations_of_a_key_are_its_new_place_then_the_copies() -> None:
    manifest = manifest_between(28, 40)
    where = destinations_of(manifest)
    assert where["blocks.1.mlp.layer1.weight"] == (
        "blocks.1.mlp.layer1.weight",
        "blocks.2.mlp.layer1.weight",
    )
    assert where["blocks.2.mlp.layer1.weight"] == ("blocks.3.mlp.layer1.weight",)
