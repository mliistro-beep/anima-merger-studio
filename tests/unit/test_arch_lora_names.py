"""The table of modules a LoRA can target, and their kohya names."""

from collections import Counter
from typing import get_args

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    SEMANTIC_CONNECTOR,
    Component,
    LoraTarget,
    TensorSpec,
    build_lora_targets,
    build_profile,
    kohya_module_name,
)

PROFILE = build_profile(GENERATIONS[28])
VERIFIED = [t for t in PROFILE.lora_targets.values() if t.verified]
UNVERIFIED = [t for t in PROFILE.lora_targets.values() if not t.verified]


def test_kohya_name_rule() -> None:
    assert kohya_module_name("blocks.0.cross_attn.k_proj") == "lora_unet_blocks_0_cross_attn_k_proj"
    assert (
        kohya_module_name("blocks.3.adaln_modulation_mlp.1")
        == "lora_unet_blocks_3_adaln_modulation_mlp_1"
    )
    assert kohya_module_name("llm_adapter.blocks.0.mlp.0") == "lora_unet_llm_adapter_blocks_0_mlp_0"
    assert (
        kohya_module_name("final_layer.adaln_modulation.1")
        == "lora_unet_final_layer_adaln_modulation_1"
    )


def test_counts_of_the_28_block_profile() -> None:
    assert len(VERIFIED) == 28 * 16 == 448
    by_component = Counter(t.component for t in VERIFIED)
    assert by_component["adaln"] == 168
    assert by_component["self_attn"] + by_component["cross_attn"] + by_component["mlp"] == 280
    assert Counter(t.group for t in UNVERIFIED) == {
        "llm_adapter": 6 * 10 + 1,
        "x_embedder": 1,
        "t_embedder": 2,
        "final_layer": 3,
    }
    assert len(UNVERIFIED) == 67
    assert len(PROFILE.lora_targets) == 515


def test_only_main_block_linears_are_verified() -> None:
    assert all(t.component is not None and t.block is not None for t in VERIFIED)
    assert all(t.component is None and t.block is None for t in UNVERIFIED)


def test_only_linear_weights_are_targets() -> None:
    for target in PROFILE.lora_targets.values():
        spec = PROFILE.tensors[target.weight_key]
        assert spec.kind == "linear"
        assert target.weight_key == target.module + ".weight"
    assert "llm_adapter.embed" not in PROFILE.lora_targets
    assert "llm_adapter.out_proj" in PROFILE.lora_targets
    assert not any(t.module.endswith(("norm", "bias")) for t in PROFILE.lora_targets.values())


def test_mappings_agree_and_round_trip() -> None:
    assert len(PROFILE.lora_by_kohya) == len(PROFILE.lora_targets)
    for module, target in PROFILE.lora_targets.items():
        assert target.module == module
        assert PROFILE.lora_by_kohya[target.kohya_name] is target


def test_target_fields_are_carried_over() -> None:
    target = PROFILE.lora_targets["blocks.27.cross_attn.k_proj"]
    assert target == LoraTarget(
        module="blocks.27.cross_attn.k_proj",
        weight_key="blocks.27.cross_attn.k_proj.weight",
        kohya_name="lora_unet_blocks_27_cross_attn_k_proj",
        group="blocks.27",
        block=27,
        component="cross_attn",
        verified=True,
    )
    final = PROFILE.lora_targets["final_layer.linear"]
    assert (final.group, final.block, final.component, final.verified) == (
        "final_layer",
        None,
        None,
        False,
    )


def test_layout_order_is_kept() -> None:
    assert list(PROFILE.lora_targets)[:2] == [
        "blocks.0.self_attn.q_proj",
        "blocks.0.self_attn.k_proj",
    ]


def test_opaque_groups_give_no_targets() -> None:
    plain = build_profile(GENERATIONS[52])
    variant = build_profile(GENERATIONS[52], SEMANTIC_CONNECTOR)
    assert variant.opaque_groups
    assert set(variant.lora_targets) == set(plain.lora_targets)
    assert len(variant.lora_targets) == 52 * 16 + 67


def test_name_collision_is_a_value_error() -> None:
    def linear(path: str) -> TensorSpec:
        return TensorSpec(path, ((1, "C"),), "g", "linear")

    tensors = {"a.b_c.weight": linear("a.b_c.weight"), "a_b.c.weight": linear("a_b.c.weight")}
    with pytest.raises(ValueError, match="lora_unet_a_b_c"):
        build_lora_targets(tensors)


def test_non_weight_linear_key_is_skipped() -> None:
    odd = TensorSpec("x.scale", ((1, "C"),), "g", "linear")
    assert build_lora_targets({"x.scale": odd}) == ({}, {})


def test_mappings_are_read_only() -> None:
    with pytest.raises(TypeError):
        PROFILE.lora_targets["x"] = VERIFIED[0]  # type: ignore[index]
    with pytest.raises(TypeError):
        PROFILE.lora_by_kohya["x"] = VERIFIED[0]  # type: ignore[index]


def test_component_is_exported_by_the_arch_package() -> None:
    assert "adaln" in get_args(Component)
    assert {t.component for t in PROFILE.lora_targets.values()} >= {"self_attn", "adaln"}
