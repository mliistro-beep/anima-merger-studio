"""The layout of Anima's text encoder (Qwen3 0.6B) and the LoRA targets it has."""

import dataclasses
from collections import Counter

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    QWEN3_0_6B,
    LoraTarget,
    TensorSpec,
    TextEncoderProfile,
    TextEncoderSpec,
    build_lora_targets,
    build_profile,
    build_text_encoder_profile,
    kohya_module_name,
)

TE = build_text_encoder_profile()
DIT = build_profile(GENERATIONS[28])
# The sizes read from qwen_3_06b_base.safetensors.
REAL_SIZES = {"E": 1024, "Q": 2048, "K": 1024, "D": 128, "F": 3072, "V": 151936}
LAYER_0 = {
    "input_layernorm.weight": (1024,),
    "post_attention_layernorm.weight": (1024,),
    "self_attn.q_proj.weight": (2048, 1024),
    "self_attn.k_proj.weight": (1024, 1024),
    "self_attn.v_proj.weight": (1024, 1024),
    "self_attn.o_proj.weight": (1024, 2048),
    "self_attn.q_norm.weight": (128,),
    "self_attn.k_norm.weight": (128,),
    "mlp.gate_proj.weight": (3072, 1024),
    "mlp.up_proj.weight": (3072, 1024),
    "mlp.down_proj.weight": (1024, 3072),
}


def test_the_real_model_has_28_layers_as_data() -> None:
    assert QWEN3_0_6B.layers == 28
    assert TE.spec is QWEN3_0_6B
    assert TE.spec.name == "qwen3-0.6b"
    assert "Qwen3 0.6B" in TE.label


def test_layout_has_the_310_keys_of_the_real_file() -> None:
    assert len(TE.tensors) == 28 * 11 + 2 == 310
    assert list(TE.tensors)[0] == "model.embed_tokens.weight"
    assert list(TE.tensors)[-1] == "model.norm.weight"
    assert Counter(s.kind for s in TE.tensors.values()) == {
        "embedding": 1,
        "norm": 28 * 4 + 1,
        "linear": 28 * 7,
    }
    assert {s.group for s in TE.tensors.values()} == {"text_encoder"}
    assert all(s.block is None and s.component is None for s in TE.tensors.values())


def test_shapes_of_the_real_model_follow_from_the_named_sizes() -> None:
    assert TE.tensors["model.embed_tokens.weight"].expected_shape(REAL_SIZES) == (151936, 1024)
    assert TE.tensors["model.norm.weight"].expected_shape(REAL_SIZES) == (1024,)
    for layer in (0, 27):
        for rel, shape in LAYER_0.items():
            assert TE.tensors[f"model.layers.{layer}.{rel}"].expected_shape(REAL_SIZES) == shape


def test_sizes_have_plain_names_and_are_defined_by_the_layout() -> None:
    symbols = {s for spec in TE.tensors.values() for _, s in spec.shape}
    assert symbols == set(REAL_SIZES)
    assert set(TE.size_names) == set(REAL_SIZES)
    assert TE.size_names["Q"] == "query width"
    defined = {s for spec in TE.tensors.values() for s in spec.defines if s}
    assert defined == set(REAL_SIZES)


def test_196_lora_targets_are_the_seven_linears_of_each_layer() -> None:
    assert len(TE.lora_targets) == 196 == len(TE.lora_by_kohya)
    assert list(TE.lora_targets)[:7] == [
        f"model.layers.0.{rel}"
        for rel in (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
    ]
    assert "model.embed_tokens" not in TE.lora_targets


def test_kohya_names_leave_out_the_model_prefix() -> None:
    target = TE.lora_by_kohya["lora_te_layers_0_mlp_down_proj"]
    assert target.weight_key == "model.layers.0.mlp.down_proj.weight"
    assert target.module == "model.layers.0.mlp.down_proj"
    assert TE.lora_targets[target.module] is target


def test_kohya_names_round_trip_and_do_not_collide_with_the_dit() -> None:
    for module, target in TE.lora_targets.items():
        assert TE.lora_by_kohya[target.kohya_name] is target
        assert target.module == module
    assert not set(TE.lora_by_kohya) & set(DIT.lora_by_kohya)
    assert all(name.startswith("lora_te_") for name in TE.lora_by_kohya)


def test_target_fields_say_text_encoder_and_unverified() -> None:
    target = TE.lora_targets["model.layers.27.self_attn.o_proj"]
    assert target == LoraTarget(
        module="model.layers.27.self_attn.o_proj",
        weight_key="model.layers.27.self_attn.o_proj.weight",
        kohya_name="lora_te_layers_27_self_attn_o_proj",
        group="text_encoder",
        block=None,
        component=None,
        verified=False,
        part="text_encoder",
    )
    assert all(t.part == "dit" for t in DIT.lora_targets.values())
    assert all(not t.verified and t.part == "text_encoder" for t in TE.lora_targets.values())


def test_kohya_module_name_with_a_part_and_an_omitted_prefix() -> None:
    assert kohya_module_name("model.layers.3.mlp.up_proj", "text_encoder", omit="model.") == (
        "lora_te_layers_3_mlp_up_proj"
    )
    assert kohya_module_name("blocks.0.mlp.layer1") == "lora_unet_blocks_0_mlp_layer1"


def test_omit_only_removes_a_leading_prefix() -> None:
    spec = TensorSpec("x.model.a.weight", ((1, "E"),), "g", "linear")
    targets, _ = build_lora_targets({spec.path: spec}, part="text_encoder", omit="model.")
    assert next(iter(targets.values())).kohya_name == "lora_te_x_model_a"


def test_a_smaller_text_encoder_is_a_value_in_the_data() -> None:
    tiny = build_text_encoder_profile(TextEncoderSpec("tiny", "Tiny", 2))
    assert len(tiny.tensors) == 2 * 11 + 2
    assert len(tiny.lora_targets) == 14


def test_the_profile_is_cached_and_immutable() -> None:
    assert build_text_encoder_profile() is TE
    assert isinstance(TE, TextEncoderProfile)
    with pytest.raises(dataclasses.FrozenInstanceError):
        TE.spec = QWEN3_0_6B  # type: ignore[misc]
    with pytest.raises(TypeError):
        TE.tensors["x"] = TE.tensors["model.norm.weight"]  # type: ignore[index]
    with pytest.raises(TypeError):
        TE.lora_targets["x"] = next(iter(TE.lora_targets.values()))  # type: ignore[index]
    with pytest.raises(TypeError):
        TE.size_names["Z"] = "x"  # type: ignore[index]
