"""detect_anima on valid 28-block checkpoints: recognition, classification, profile data."""

from collections import Counter
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from anima_merger.core.arch import AnimaModel, detect_anima
from anima_merger.core.io import read_header
from tests.synthetic import PREFIX_AESTHETIC, PREFIX_BASE, write_checkpoint
from tests.unit.arch_helpers import header_of, tiny_shapes, write_shapes

PREFIXES = [PREFIX_BASE, PREFIX_AESTHETIC]


@pytest.fixture(params=PREFIXES)
def model(request: pytest.FixtureRequest, tmp_path: Path) -> AnimaModel:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=28, prefix=request.param)
    return detect_anima(read_header(path))


@pytest.mark.parametrize("prefix", PREFIXES)
def test_recognizes_both_prefixes(tmp_path: Path, prefix: str) -> None:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=28, prefix=prefix)
    found = detect_anima(read_header(path))
    assert found.prefix == prefix
    assert found.block_count == 28
    assert found.generation == "anima-2b"
    assert found.path == path
    assert found.dtypes == ("BF16",)
    assert len(found.keys) == 685


def test_every_key_is_classified_with_its_file_key(model: AnimaModel) -> None:
    for key, info in model.keys.items():
        assert info.key == key
        assert info.key == model.prefix + info.canonical


def test_keys_keep_the_order_of_the_file(tmp_path: Path) -> None:
    header = header_of(tmp_path / "c.safetensors")
    assert list(detect_anima(header).keys) == list(header.tensors)


# (canonical key, group, block, component, kind)
REPRESENTATIVE = [
    ("blocks.5.self_attn.q_proj.weight", "blocks.5", 5, "self_attn", "linear"),
    ("blocks.5.self_attn.q_norm.weight", "blocks.5", 5, "self_attn", "norm"),
    ("blocks.27.cross_attn.k_norm.weight", "blocks.27", 27, "cross_attn", "norm"),
    ("blocks.0.cross_attn.v_proj.weight", "blocks.0", 0, "cross_attn", "linear"),
    ("blocks.0.mlp.layer1.weight", "blocks.0", 0, "mlp", "linear"),
    ("blocks.3.adaln_modulation_cross_attn.2.weight", "blocks.3", 3, "adaln", "linear"),
    ("blocks.9.adaln_modulation_mlp.1.weight", "blocks.9", 9, "adaln", "linear"),
    ("x_embedder.proj.1.weight", "x_embedder", None, None, "linear"),
    ("t_embedder.1.linear_2.weight", "t_embedder", None, None, "linear"),
    ("t_embedding_norm.weight", "t_embedder", None, None, "norm"),
    ("final_layer.linear.weight", "final_layer", None, None, "linear"),
    ("final_layer.adaln_modulation.2.weight", "final_layer", None, None, "linear"),
    ("llm_adapter.embed.weight", "llm_adapter", None, None, "embedding"),
    ("llm_adapter.norm.weight", "llm_adapter", None, None, "norm"),
    ("llm_adapter.out_proj.weight", "llm_adapter", None, None, "linear"),
    ("llm_adapter.out_proj.bias", "llm_adapter", None, None, "bias"),
    ("llm_adapter.blocks.2.mlp.0.bias", "llm_adapter", None, None, "bias"),
    ("llm_adapter.blocks.5.norm_mlp.weight", "llm_adapter", None, None, "norm"),
    ("llm_adapter.blocks.0.self_attn.q_proj.weight", "llm_adapter", None, None, "linear"),
    ("llm_adapter.blocks.1.cross_attn.k_norm.weight", "llm_adapter", None, None, "norm"),
]


@pytest.mark.parametrize(("canonical", "group", "block", "component", "kind"), REPRESENTATIVE)
def test_representative_keys(
    model: AnimaModel,
    canonical: str,
    group: str,
    block: int | None,
    component: str | None,
    kind: str,
) -> None:
    info = model.keys[model.prefix + canonical]
    assert (info.canonical, info.group, info.block, info.component, info.kind) == (
        canonical,
        group,
        block,
        component,
        kind,
    )


def test_counts_by_group_component_and_kind(model: AnimaModel) -> None:
    infos = list(model.keys.values())
    by_group = Counter(i.group for i in infos)
    assert all(by_group[f"blocks.{n}"] == 20 for n in range(28))
    assert by_group["x_embedder"] == 1
    assert by_group["t_embedder"] == 3
    assert by_group["final_layer"] == 3
    assert by_group["llm_adapter"] == 118
    assert sum(by_group.values()) == 685
    components = Counter(i.component for i in infos if i.block == 0)
    assert components == {"self_attn": 6, "cross_attn": 6, "mlp": 2, "adaln": 6}
    assert all(i.component is None for i in infos if i.block is None)
    assert Counter(i.kind for i in infos) == {
        "linear": 515,
        "norm": 156,
        "bias": 13,
        "embedding": 1,
    }


def test_block_order_is_the_slider_order(model: AnimaModel) -> None:
    expected = (
        ["x_embedder", "t_embedder", "llm_adapter"]
        + [f"blocks.{n}" for n in range(28)]
        + ["final_layer"]
    )
    assert list(model.profile.block_order) == expected
    assert isinstance(model.profile.block_order, tuple)


def test_preserved_data_for_the_28_block_generation(model: AnimaModel) -> None:
    assert model.profile.preserved_groups == ("llm_adapter",)
    preserved = model.preserved_keys
    assert len(preserved) == 118
    assert all(k.startswith(model.prefix + "llm_adapter.") for k in preserved)
    assert model.prefix + "llm_adapter.blocks.0.cross_attn.q_proj.weight" in preserved


def test_prefix_helpers(model: AnimaModel) -> None:
    assert model.canonical(model.prefix + "t_embedding_norm.weight") == "t_embedding_norm.weight"
    assert model.file_key("t_embedding_norm.weight") == model.prefix + "t_embedding_norm.weight"
    with pytest.raises(ValueError, match="does not start with"):
        model.canonical("other.t_embedding_norm.weight")


def test_result_is_immutable(model: AnimaModel) -> None:
    with pytest.raises(FrozenInstanceError):
        model.prefix = "x."  # type: ignore[misc]
    with pytest.raises(TypeError):
        model.keys["new"] = next(iter(model.keys.values()))  # type: ignore[index]
    with pytest.raises(FrozenInstanceError):
        next(iter(model.keys.values())).group = "x"  # type: ignore[misc]


def test_dtypes_are_reported_not_required(tmp_path: Path) -> None:
    shapes = tiny_shapes()
    header = write_shapes(
        tmp_path / "c.safetensors", shapes, {PREFIX_BASE + "t_embedding_norm.weight": "F32"}
    )
    assert detect_anima(header).dtypes == ("BF16", "F32")
    f32 = write_checkpoint(tmp_path / "f.safetensors", blocks=28, dtype="F32")
    assert detect_anima(read_header(f32)).dtypes == ("F32",)
