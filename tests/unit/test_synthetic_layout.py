"""Key layout of the synthetic generator: dims, checkpoints, LoRAs."""

import dataclasses
from collections.abc import Mapping

import pytest

from tests.synthetic import (
    ANIMA_2_9B,
    ANIMA_2B,
    ANIMA_3_8B,
    DEFAULT_RANK,
    PREFIX_AESTHETIC,
    PREFIX_BASE,
    REAL_DIMS,
    TINY_DIMS,
    SyntheticDims,
    checkpoint_layout,
    kohya_module_name,
    lora_layout,
    lora_modules,
)

D = TINY_DIMS
C, T, A = D.hidden, D.text, D.adaln


# --- constants and dims ---------------------------------------------------------------------


def test_generation_constants() -> None:
    assert (ANIMA_2B, ANIMA_2_9B, ANIMA_3_8B) == (28, 40, 52)
    assert (PREFIX_BASE, PREFIX_AESTHETIC) == ("net.", "model.diffusion_model.")


def test_real_dims_are_the_documented_ones() -> None:
    r = REAL_DIMS
    assert (r.hidden, r.text, r.adaln, r.head, r.adapter_head) == (2048, 1024, 256, 128, 64)
    assert (r.vocab, r.mlp_ratio, r.in_channels, r.out_channels) == (32128, 4, 68, 64)
    assert (r.pos_seq, r.pos_spatial, r.pos_temporal) == (256, 21, 22)
    assert (r.te_hidden, r.te_q_out, r.te_kv_out, r.te_mlp, r.te_layers) == (
        1024,
        2048,
        1024,
        3072,
        28,
    )


def test_tiny_dims_are_small() -> None:
    sizes = [getattr(D, f.name) for f in dataclasses.fields(D) if f.name != "te_layers"]
    assert max(sizes) <= 32
    assert D.te_layers == 28


def test_tiny_dims_fields_default_rank_and_derived_widths_are_pairwise_distinct() -> None:
    named = {f.name: getattr(D, f.name) for f in dataclasses.fields(D)}
    named["rank"] = DEFAULT_RANK
    named["mlp"] = D.mlp
    named["adapter_mlp"] = D.adapter_mlp
    named["2*hidden"] = 2 * D.hidden
    named["3*hidden"] = 3 * D.hidden
    by_value: dict[int, list[str]] = {}
    for name, value in named.items():
        by_value.setdefault(value, []).append(name)
    assert {v: n for v, n in by_value.items() if len(n) > 1} == {}


def test_dims_are_frozen() -> None:
    with pytest.raises(AttributeError):
        D.hidden = 3  # type: ignore[misc]
    assert isinstance(D, SyntheticDims)


# --- checkpoint layout ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocks", "count"), [(ANIMA_2B, 685), (ANIMA_2_9B, 928), (ANIMA_3_8B, 1168)]
)
@pytest.mark.parametrize("prefix", [PREFIX_BASE, PREFIX_AESTHETIC])
def test_checkpoint_tensor_counts(blocks: int, count: int, prefix: str) -> None:
    layout = checkpoint_layout(blocks, prefix=prefix, dims=D)
    assert len(layout) == count
    assert all(key.startswith(prefix) for key in layout)


def test_checkpoint_block_has_twenty_tensors() -> None:
    layout = checkpoint_layout(2, pos_embedder=False)
    assert sum(k.startswith("net.blocks.1.") for k in layout) == 20


@pytest.mark.parametrize("blocks", [ANIMA_2_9B, ANIMA_3_8B])
def test_pos_embedder_in_the_40_and_52_block_generations(blocks: int) -> None:
    layout = checkpoint_layout(blocks)
    assert layout["net.pos_embedder.seq"] == (D.pos_seq,)
    assert layout["net.pos_embedder.dim_spatial_range"] == (D.pos_spatial,)
    assert layout["net.pos_embedder.dim_temporal_range"] == (D.pos_temporal,)


def test_no_pos_embedder_in_the_28_block_generation() -> None:
    assert not any("pos_embedder" in k for k in checkpoint_layout(ANIMA_2B))


def test_pos_embedder_can_be_chosen_explicitly() -> None:
    assert "net.pos_embedder.seq" in checkpoint_layout(3, pos_embedder=True)
    assert "net.pos_embedder.seq" not in checkpoint_layout(3, pos_embedder=False)
    assert "net.pos_embedder.seq" in checkpoint_layout(28, pos_embedder=True)
    assert "net.pos_embedder.seq" not in checkpoint_layout(40, pos_embedder=False)


@pytest.mark.parametrize("blocks", [1, 3, 27, 29, 39, 41, 51, 53])
def test_pos_embedder_must_be_explicit_for_other_block_counts(blocks: int) -> None:
    with pytest.raises(ValueError, match="pos_embedder"):
        checkpoint_layout(blocks)


def test_checkpoint_options_after_blocks_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        checkpoint_layout(28, PREFIX_BASE)  # type: ignore[call-arg]


def test_checkpoint_shape_relations() -> None:
    layout = checkpoint_layout(1, prefix="", pos_embedder=False)
    assert layout["blocks.0.cross_attn.k_proj.weight"] == (C, T)
    assert layout["blocks.0.cross_attn.v_proj.weight"] == (C, T)
    assert layout["blocks.0.cross_attn.q_proj.weight"] == (C, C)
    assert layout["blocks.0.self_attn.k_proj.weight"] == (C, C)
    assert layout["blocks.0.self_attn.q_norm.weight"] == (D.head,)
    assert layout["blocks.0.cross_attn.k_norm.weight"] == (D.head,)
    for part in ("self_attn", "cross_attn", "mlp"):
        assert layout[f"blocks.0.adaln_modulation_{part}.1.weight"] == (A, C)
        assert layout[f"blocks.0.adaln_modulation_{part}.2.weight"] == (3 * C, A)
    assert layout["blocks.0.mlp.layer1.weight"] == (4 * C, C)
    assert layout["blocks.0.mlp.layer2.weight"] == (C, 4 * C)
    assert layout["final_layer.adaln_modulation.1.weight"] == (A, C)
    assert layout["final_layer.adaln_modulation.2.weight"] == (2 * C, A)
    assert layout["final_layer.linear.weight"] == (D.out_channels, C)
    assert layout["t_embedder.1.linear_1.weight"] == (C, C)
    assert layout["t_embedder.1.linear_2.weight"] == (3 * C, C)
    assert layout["t_embedding_norm.weight"] == (C,)
    assert layout["x_embedder.proj.1.weight"] == (C, D.in_channels)


def test_checkpoint_llm_adapter_relations() -> None:
    layout = checkpoint_layout(1, prefix="", pos_embedder=False)
    adapter = [k for k in layout if k.startswith("llm_adapter.")]
    assert len([k for k in adapter if k.startswith("llm_adapter.blocks.")]) == 6 * 19
    assert not any(k.startswith("llm_adapter.blocks.6.") for k in adapter)
    p = "llm_adapter.blocks.5."
    for attn in ("self_attn", "cross_attn"):
        for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
            assert layout[f"{p}{attn}.{proj}.weight"] == (T, T)
        assert layout[f"{p}{attn}.q_norm.weight"] == (D.adapter_head,)
        assert layout[f"{p}{attn}.k_norm.weight"] == (D.adapter_head,)
    assert layout[f"{p}mlp.0.weight"] == (4 * T, T)
    assert layout[f"{p}mlp.0.bias"] == (4 * T,)
    assert layout[f"{p}mlp.2.weight"] == (T, 4 * T)
    assert layout[f"{p}mlp.2.bias"] == (T,)
    for norm in ("norm_self_attn", "norm_cross_attn", "norm_mlp"):
        assert layout[f"{p}{norm}.weight"] == (T,)
    assert layout["llm_adapter.embed.weight"] == (D.vocab, T)
    assert layout["llm_adapter.norm.weight"] == (T,)
    assert layout["llm_adapter.out_proj.weight"] == (T, T)
    assert layout["llm_adapter.out_proj.bias"] == (T,)


def test_checkpoint_layout_rejects_bad_block_count() -> None:
    with pytest.raises(ValueError, match="blocks"):
        checkpoint_layout(0, pos_embedder=False)


def test_checkpoint_key_order_is_blocks_then_head_then_adapter_then_pos_embedder() -> None:
    keys = list(checkpoint_layout(ANIMA_2_9B))
    assert keys[0] == "net.blocks.0.self_attn.q_proj.weight"
    assert keys.index("net.final_layer.linear.weight") == 40 * 20 + 2
    assert keys[-3:] == [
        "net.pos_embedder.seq",
        "net.pos_embedder.dim_spatial_range",
        "net.pos_embedder.dim_temporal_range",
    ]
    assert keys[-4] == "net.llm_adapter.out_proj.bias"


def test_layouts_are_read_only() -> None:
    layout = checkpoint_layout(1, pos_embedder=False)
    assert isinstance(layout, Mapping)
    with pytest.raises(TypeError):
        layout["x"] = (1,)  # type: ignore[index]
    with pytest.raises(TypeError):
        del layout["net.t_embedding_norm.weight"]  # type: ignore[attr-defined]
    lora = lora_layout(1)
    with pytest.raises(TypeError):
        lora["x"] = ()  # type: ignore[index]


# --- LoRA layout ----------------------------------------------------------------------------


def module_count(layout: Mapping[str, tuple[int, ...]], suffix: str) -> int:
    return sum(k.endswith(suffix) for k in layout)


@pytest.mark.parametrize(
    ("blocks", "modules", "count"),
    [
        (28, "standard", 280),
        (28, "with_adaln", 448),
        (40, "standard", 400),
        (40, "with_adaln", 640),
    ],
)
def test_lora_module_counts(blocks: int, modules: str, count: int) -> None:
    kohya = lora_layout(blocks, fmt="kohya", modules=modules, dims=D)  # type: ignore[arg-type]
    assert module_count(kohya, ".lora_down.weight") == count
    assert module_count(kohya, ".lora_up.weight") == count
    assert module_count(kohya, ".alpha") == count
    assert len(kohya) == 3 * count
    peft = lora_layout(blocks, fmt="peft", modules=modules, dims=D)  # type: ignore[arg-type]
    assert module_count(peft, ".lora_A.weight") == count
    assert module_count(peft, ".lora_B.weight") == count
    assert len(peft) == 2 * count
    assert not any(k.endswith("alpha") for k in peft)


def test_lora_text_encoder_adds_196_kohya_modules() -> None:
    plain = lora_layout(28)
    with_te = lora_layout(28, text_encoder=True)
    assert module_count(with_te, ".alpha") == 280 + 196
    assert len(with_te) - len(plain) == 196 * 3
    assert "lora_te_layers_27_self_attn_o_proj.lora_down.weight" in with_te
    assert "lora_te_layers_0_mlp_gate_proj.alpha" in with_te


def test_lora_text_encoder_is_kohya_only() -> None:
    with pytest.raises(ValueError, match="text encoder"):
        lora_layout(28, fmt="peft", text_encoder=True)


def test_lora_key_names() -> None:
    kohya = lora_layout(1, modules="with_adaln")
    assert "lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight" in kohya
    assert "lora_unet_blocks_0_adaln_modulation_self_attn_1.lora_up.weight" in kohya
    assert "lora_unet_blocks_0_mlp_layer1.alpha" in kohya
    peft = lora_layout(1, fmt="peft", modules="with_adaln")
    assert "diffusion_model.blocks.0.cross_attn.k_proj.lora_A.weight" in peft
    assert "diffusion_model.blocks.0.adaln_modulation_mlp.2.lora_B.weight" in peft


def test_kohya_module_name_of_a_unet_and_of_a_text_encoder_module() -> None:
    unet, te = lora_modules(1, text_encoder=True)[0], lora_modules(1, text_encoder=True)[-1]
    assert kohya_module_name(unet) == "lora_unet_blocks_0_self_attn_q_proj"
    assert kohya_module_name(te) == "lora_te_layers_27_mlp_down_proj"


def test_lora_alpha_is_a_scalar_and_rank_sets_the_inner_dimension() -> None:
    layout = lora_layout(1, rank=1)
    assert layout["lora_unet_blocks_0_cross_attn_k_proj.alpha"] == ()
    assert layout["lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight"] == (1, T)
    assert layout["lora_unet_blocks_0_cross_attn_k_proj.lora_up.weight"] == (C, 1)


def test_lora_default_rank_is_the_documented_constant() -> None:
    layout = lora_layout(1)
    assert layout["lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight"] == (DEFAULT_RANK, T)


@pytest.mark.parametrize("blocks", [28, 40])
@pytest.mark.parametrize("modules", ["standard", "with_adaln"])
def test_every_unet_module_maps_onto_a_checkpoint_weight(blocks: int, modules: str) -> None:
    checkpoint = checkpoint_layout(blocks)
    kwargs = {"modules": modules, "dims": D}
    kohya = lora_layout(blocks, fmt="kohya", rank=1, **kwargs)  # type: ignore[arg-type]
    peft = lora_layout(blocks, fmt="peft", rank=1, **kwargs)  # type: ignore[arg-type]
    mods = lora_modules(blocks, modules=modules, dims=D)  # type: ignore[arg-type]
    assert len(mods) == module_count(kohya, ".alpha")
    for mod in mods:
        target = checkpoint[PREFIX_BASE + mod.path + ".weight"]
        assert target == (mod.out_dim, mod.in_dim)
        stem = kohya_module_name(mod)
        assert kohya[stem + ".lora_down.weight"] == (1, target[1])
        assert kohya[stem + ".lora_up.weight"] == (target[0], 1)
        assert peft[f"diffusion_model.{mod.path}.lora_A.weight"] == (1, target[1])
        assert peft[f"diffusion_model.{mod.path}.lora_B.weight"] == (target[0], 1)


def test_text_encoder_modules_have_consistent_shapes() -> None:
    mods = [m for m in lora_modules(28, text_encoder=True) if m.text_encoder]
    assert len(mods) == 196
    by_path = {m.path: (m.out_dim, m.in_dim) for m in mods}
    h, q, kv, i = D.te_hidden, D.te_q_out, D.te_kv_out, D.te_mlp
    assert by_path["layers.3.self_attn.q_proj"] == (q, h)
    assert by_path["layers.3.self_attn.k_proj"] == (kv, h)
    assert by_path["layers.3.self_attn.v_proj"] == (kv, h)
    assert by_path["layers.3.self_attn.o_proj"] == (h, q)
    assert by_path["layers.3.mlp.gate_proj"] == (i, h)
    assert by_path["layers.3.mlp.up_proj"] == (i, h)
    assert by_path["layers.3.mlp.down_proj"] == (h, i)
    layout = lora_layout(28, text_encoder=True, rank=1)
    assert layout["lora_te_layers_3_mlp_down_proj.lora_down.weight"] == (1, i)
    assert layout["lora_te_layers_3_mlp_down_proj.lora_up.weight"] == (h, 1)


def test_lora_layout_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="format"):
        lora_layout(1, fmt="lycoris")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="module set"):
        lora_layout(1, modules="everything")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rank"):
        lora_layout(1, rank=0)
    with pytest.raises(ValueError, match="blocks"):
        lora_layout(0)


def test_lora_options_after_blocks_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        lora_layout(1, "kohya")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        lora_modules(1, "standard")  # type: ignore[call-arg]
