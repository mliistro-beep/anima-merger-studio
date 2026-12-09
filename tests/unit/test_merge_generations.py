"""Merges across generations: A is the larger model, B maps onto it by the manifest."""

from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import GENERATIONS, build_profile, detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.methods import model_stock
from anima_merger.core.safety import SafetyCheckFailed
from anima_merger.core.safety_types import Code
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored
from tests.unit.merge_helpers import ckpt, merge, same_bytes
from tests.unit.remap_helpers import checkpoint_with_connector

LAYER = "mlp.layer1.weight"


def per_block(blocks: int) -> int:
    profile = build_profile(GENERATIONS[blocks])
    return len([key for key in profile.tensors if key.startswith("blocks.0.")])


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [
        ckpt(tmp_path, "a40.safetensors", blocks=40, seed=1),
        ckpt(tmp_path, "b28.safetensors", blocks=28, seed=2),
    ]


def test_old_blocks_meet_the_block_the_manifest_gives_and_new_ones_keep_a(
    tmp_path: Path, pair: list[Path]
) -> None:
    result, out = merge(tmp_path, pair, glob=1.0)
    a40, b28 = pair
    assert detect_anima(read_header(out)).block_count == 40
    assert list(stored(out)) == list(stored(a40))
    # new block 3 is old block 2 of the 28-block model (manifest 28 to 40: insertions at 2, 5, 8...)
    assert same_bytes(out, b28, f"net.blocks.3.{LAYER}", f"net.blocks.2.{LAYER}")
    assert same_bytes(out, b28, f"net.blocks.0.{LAYER}")
    assert same_bytes(out, b28, f"net.blocks.4.{LAYER}", f"net.blocks.3.{LAYER}")
    # new block 2 is an inserted block: model A's own values stay
    assert same_bytes(out, a40, f"net.blocks.2.{LAYER}")
    assert result.stats.kept_unmatched == 12 * per_block(40)


def test_the_pos_embedder_buffers_are_copied_from_a_whatever_the_weight(
    tmp_path: Path, pair: list[Path]
) -> None:
    result, out = merge(tmp_path, pair, glob=1.0)
    pos = [key for key in stored(pair[0]) if "pos_embedder" in key]
    assert len(pos) == 3
    for key in pos:
        assert same_bytes(out, pair[0], key)
    assert result.stats.copied == 3


def test_the_extras_of_b_meet_the_extras_of_a_one_to_one(tmp_path: Path, pair: list[Path]) -> None:
    _, out = merge(tmp_path, pair, glob=1.0)
    for key in ("net.llm_adapter.embed.weight", "net.x_embedder.proj.1.weight"):
        assert same_bytes(out, pair[1], key)


def test_a_half_weight_blends_the_old_blocks_at_the_mapped_positions(
    tmp_path: Path, pair: list[Path]
) -> None:
    _, out = merge(tmp_path, pair, glob=0.5)
    got, a, b = (reference_tensors(p) for p in (out, *pair))
    key = f"net.blocks.3.{LAYER}"
    expected = (a[key].double() + b[f"net.blocks.2.{LAYER}"].double()) * 0.5
    torch.testing.assert_close(got[key].double(), expected, rtol=1e-2, atol=1e-3)
    assert torch.equal(got[f"net.blocks.2.{LAYER}"], a[f"net.blocks.2.{LAYER}"])


def test_from_source_blends_a_new_block_with_the_block_it_was_copied_from(
    tmp_path: Path, pair: list[Path]
) -> None:
    result, out = merge(tmp_path, pair, glob=1.0, new_blocks="from_source")
    assert same_bytes(out, pair[1], f"net.blocks.2.{LAYER}", f"net.blocks.1.{LAYER}")
    assert result.stats.kept_unmatched == 0
    assert result.recipe.new_blocks == "from_source"
    assert any("unverified" in w for w in result.warnings)
    assert Code.MERGE_NEW_BLOCKS_FROM_SOURCE in {finding.code for finding in result.findings}


def test_from_source_uses_the_weight_at_the_key_of_a(tmp_path: Path, pair: list[Path]) -> None:
    from tests.unit.merge_helpers import weights_for

    weights = weights_for(pair[0], 0.0).with_block(2, 1.0)  # block 2 of A: an inserted one
    _, out = merge(tmp_path, pair, weights=weights, new_blocks="from_source")
    assert same_bytes(out, pair[1], f"net.blocks.2.{LAYER}", f"net.blocks.1.{LAYER}")
    assert same_bytes(out, pair[0], f"net.blocks.3.{LAYER}")


def test_the_generations_differ_warning_is_returned_and_the_merge_goes_on(
    tmp_path: Path, pair: list[Path]
) -> None:
    result, out = merge(tmp_path, pair)
    assert out.exists()
    assert any("different generations" in w for w in result.warnings)


def test_a_smaller_a_is_refused_before_any_file(tmp_path: Path, pair: list[Path]) -> None:
    with pytest.raises(SafetyCheckFailed, match="larger"):
        merge(tmp_path, [pair[1], pair[0]])
    assert names_in_dir(tmp_path) == ["a40.safetensors", "b28.safetensors"]


def test_the_connector_of_a_is_kept_when_b_has_none(tmp_path: Path) -> None:
    a52 = checkpoint_with_connector(tmp_path / "a52.safetensors", blocks=52)
    b28 = ckpt(tmp_path, "b28.safetensors", blocks=28, seed=2)
    result, out = merge(tmp_path, [a52, b28], glob=1.0)
    connector = [key for key in stored(a52) if "anima_v2_connector" in key]
    assert connector
    for key in connector:
        assert same_bytes(out, a52, key)
    # block 4 of 52 is old block 2 of the 28-block model (manifest 28 to 52)
    assert same_bytes(out, b28, f"net.blocks.4.{LAYER}", f"net.blocks.2.{LAYER}")
    assert any("Semantic Connector" in w for w in result.warnings)
    assert result.stats.copied == len(connector) + 3


def test_three_models_each_map_through_their_own_key_map(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", blocks=40, seed=1, dtype="F32")
    b = ckpt(tmp_path, "b.safetensors", blocks=40, seed=2, dtype="F32")
    c = ckpt(tmp_path, "c.safetensors", blocks=28, seed=3, dtype="F32")
    result, out = merge(tmp_path, [a, b, c], method="model_stock", glob=1.0)
    got, ta, tb, tc = (reference_tensors(p) for p in (out, a, b, c))
    key3, key2 = f"net.blocks.3.{LAYER}", f"net.blocks.2.{LAYER}"
    expected = model_stock(ta[key3], [tb[key3], tc[key2]], 1.0)
    torch.testing.assert_close(got[key3], expected, rtol=1e-6, atol=1e-6)
    # block 2 of A is inserted: C has nothing for it, so A's tensor stays and is counted
    assert torch.equal(got[key2], ta[key2])
    assert result.stats.kept_unmatched == 12 * per_block(40)


def test_inputs_with_another_prefix_meet_by_canonical_name(tmp_path: Path) -> None:
    a = ckpt(tmp_path, "a.safetensors", seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2, prefix="model.diffusion_model.")
    _, out = merge(tmp_path, [a, b], glob=1.0)
    for key in stored(out):
        assert same_bytes(out, b, key, "model.diffusion_model." + key[len("net.") :])
