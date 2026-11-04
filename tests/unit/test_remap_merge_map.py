"""M1.7 part D: which tensor of model B meets each tensor of model A in a merge."""

import dataclasses
from pathlib import Path

import pytest

from anima_merger.core.arch import (
    PREFIXES,
    AnimaModel,
    CannotRemapDown,
    detect_anima,
)
from anima_merger.core.io import read_header
from anima_merger.core.remap_errors import UnknownNewBlocksMode
from anima_merger.core.remap_merge_map import NEW_BLOCKS_LABELS, KeyMatch, merge_key_map
from anima_merger.core.weights import BlockWeights
from tests.synthetic import write_checkpoint
from tests.unit.remap_helpers import checkpoint_with_connector
from tests.unit.remap_weights_helpers import origin_key

NET, DIFFUSION = PREFIXES


def model(tmp_path: Path, blocks: int, prefix: str = NET, *, connector: bool = False) -> AnimaModel:
    name = f"m{blocks}{'c' if connector else ''}{len(prefix)}.safetensors"
    if connector:
        path = checkpoint_with_connector(tmp_path / name, blocks=blocks, prefix=prefix)
    else:
        path = write_checkpoint(tmp_path / name, blocks=blocks, prefix=prefix)
    return detect_anima(read_header(path))


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_two_models_of_one_generation_map_every_blended_key_to_itself(
    tmp_path: Path, blocks: int
) -> None:
    a = model(tmp_path, blocks)
    b = model(tmp_path, blocks, DIFFUSION)
    result = merge_key_map(a, b)
    probe = BlockWeights(a.profile)
    for key, match in result.matches.items():
        if probe.is_copied(key):
            assert match == KeyMatch(None)
        else:
            assert match == KeyMatch(DIFFUSION + key)
    assert set(result.matches) == {info.canonical for info in a.keys.values()}


def test_buffers_and_opaque_groups_of_a_are_never_matched(tmp_path: Path) -> None:
    a = model(tmp_path, 52, connector=True)
    result = merge_key_map(a, model(tmp_path, 52))
    copied = [k for k in result.matches if k.startswith(("pos_embedder.", "anima_v2_connector."))]
    assert len(copied) == 3 + 6
    assert all(result.matches[k] == KeyMatch(None) for k in copied)


def test_old_blocks_of_a_smaller_b_follow_the_manifest_and_new_ones_keep_a(
    tmp_path: Path,
) -> None:
    a, b = model(tmp_path, 40), model(tmp_path, 28, DIFFUSION)
    result = merge_key_map(a, b)
    assert result.new_blocks == "keep_a"
    assert result.matches["blocks.3.mlp.layer1.weight"] == KeyMatch(
        DIFFUSION + "blocks.2.mlp.layer1.weight"
    )
    assert result.matches["blocks.2.mlp.layer1.weight"] == KeyMatch(None)  # inserted: A's own
    assert result.matches["llm_adapter.blocks.0.self_attn.q_proj.weight"] == KeyMatch(
        DIFFUSION + "llm_adapter.blocks.0.self_attn.q_proj.weight"
    )
    assert result.matches["pos_embedder.seq"] == KeyMatch(None)
    assert result.unused_b_keys == ()
    used = [m.b_key for m in result.matches.values() if m.b_key is not None]
    assert len(used) == len(set(used))  # each tensor of B meets one tensor of A


@pytest.mark.parametrize(("small", "large"), [(28, 40), (28, 52), (40, 52)])
def test_every_old_block_key_matches_the_key_the_manifest_gives(
    tmp_path: Path, small: int, large: int
) -> None:
    a, b = model(tmp_path, large), model(tmp_path, small, DIFFUSION)
    result = merge_key_map(a, b)
    manifest_oracle = {
        key: DIFFUSION + origin_key(key, small, large)
        for key in result.matches
        if key.startswith("blocks.")
    }
    placed = {k: m.b_key for k, m in result.matches.items() if k.startswith("blocks.") and m.b_key}
    assert placed
    assert all(manifest_oracle[k] == v for k, v in placed.items())
    assert len(placed) == len([k for k in b.keys.values() if k.group.startswith("blocks.")])


def test_new_blocks_can_come_from_the_block_they_are_a_copy_of_and_are_marked(
    tmp_path: Path,
) -> None:
    a, b = model(tmp_path, 40), model(tmp_path, 28, DIFFUSION)
    result = merge_key_map(a, b, new_blocks="from_source")
    assert result.new_blocks == "from_source"
    assert result.matches["blocks.2.mlp.layer1.weight"] == KeyMatch(
        DIFFUSION + "blocks.1.mlp.layer1.weight", from_source=True
    )
    assert result.matches["blocks.36.cross_attn.q_norm.weight"] == KeyMatch(
        DIFFUSION + "blocks.24.cross_attn.q_norm.weight", from_source=True
    )
    assert result.matches["blocks.3.mlp.layer1.weight"].from_source is False
    marked = {k for k, m in result.matches.items() if m.from_source}
    assert {k.split(".")[1] for k in marked} == {
        str(n) for n in (2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36)
    }
    assert result.matches["pos_embedder.seq"] == KeyMatch(None)


def test_the_label_of_from_source_says_the_effect_is_unverified_and_why() -> None:
    label = NEW_BLOCKS_LABELS["from_source"]
    assert "unverified" in label.lower() or "to verify" in label.lower()
    assert "zero" in label
    assert NEW_BLOCKS_LABELS["keep_a"]


def test_the_keys_of_b_with_no_destination_are_reported_not_dropped(tmp_path: Path) -> None:
    a = model(tmp_path, 52)
    b = model(tmp_path, 52, DIFFUSION, connector=True)
    result = merge_key_map(a, b)
    expected = sorted(
        key for key, info in b.keys.items() if info.group in ("anima_v2_connector", "pos_embedder")
    )
    assert sorted(result.unused_b_keys) == expected
    assert sum("anima_v2_connector" in key for key in result.unused_b_keys) == 6


def test_a_smaller_than_b_is_cannot_remap_down_and_says_which_goes_first(tmp_path: Path) -> None:
    a, b = model(tmp_path, 28), model(tmp_path, 40, DIFFUSION)
    with pytest.raises(CannotRemapDown) as caught:
        merge_key_map(a, b)
    text = str(caught.value)
    assert "model A" in text
    assert "28" in text
    assert "40" in text
    assert "larger" in text


def test_an_unknown_way_of_filling_new_blocks_is_refused(tmp_path: Path) -> None:
    a = model(tmp_path, 40)
    with pytest.raises(UnknownNewBlocksMode, match="keep_a"):
        merge_key_map(a, a, new_blocks="average")  # type: ignore[arg-type]


def test_the_map_is_immutable(tmp_path: Path) -> None:
    result = merge_key_map(model(tmp_path, 28), model(tmp_path, 28, DIFFUSION))
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.unused_b_keys = ()  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.matches["x"] = KeyMatch(None)  # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        KeyMatch(None).b_key = "x"  # type: ignore[misc]


def test_the_map_carries_the_label_of_the_way_it_was_made(tmp_path: Path) -> None:
    a, b = model(tmp_path, 40), model(tmp_path, 28, DIFFUSION)
    assert merge_key_map(a, b).label == NEW_BLOCKS_LABELS["keep_a"]
    assert merge_key_map(a, b, new_blocks="from_source").label == NEW_BLOCKS_LABELS["from_source"]
