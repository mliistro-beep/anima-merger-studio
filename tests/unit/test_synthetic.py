import struct
from collections import Counter
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from tests.synthetic import (
    ANIMA_2_9B,
    ANIMA_2B,
    ANIMA_3_8B,
    PREFIX_AESTHETIC,
    PREFIX_BASE,
    REAL_DIMS,
    TINY_DIMS,
    SyntheticDims,
    checkpoint_layout,
    encode_values,
    lora_layout,
    lora_modules,
    write_checkpoint,
    write_lora,
)

D = TINY_DIMS
C, T, A = D.hidden, D.text, D.adaln


def decode_bf16(raw: bytes) -> list[float]:
    # BF16 is the top half of a float32: little-endian bytes get two zero low bytes in front.
    return [struct.unpack("<f", b"\x00\x00" + raw[i : i + 2])[0] for i in range(0, len(raw), 2)]


def tensor_bytes(path: Path, name: str) -> bytes:
    header = read_header(path)
    info = header.tensors[name]
    start = 8 + header.header_size + info.data_offsets[0]
    return path.read_bytes()[start : start + info.nbytes]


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


def test_tiny_dims_are_small_and_distinct() -> None:
    values = [D.hidden, D.text, D.adaln, D.head, D.vocab]
    assert max(values) <= 8
    assert len(set(values)) == len(values)
    assert D.te_layers == 28


def test_dims_are_frozen() -> None:
    with pytest.raises(AttributeError):
        D.hidden = 3  # type: ignore[misc]
    assert isinstance(D, SyntheticDims)


# --- checkpoint layout ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("blocks", "count"), [(ANIMA_2B, 685), (ANIMA_2_9B, 928), (ANIMA_3_8B, 928 + 12 * 20)]
)
@pytest.mark.parametrize("prefix", [PREFIX_BASE, PREFIX_AESTHETIC])
def test_checkpoint_tensor_counts(blocks: int, count: int, prefix: str) -> None:
    layout = checkpoint_layout(blocks, prefix, D)
    assert len(layout) == count
    assert all(key.startswith(prefix) for key in layout)


def test_checkpoint_block_has_twenty_tensors() -> None:
    layout = checkpoint_layout(2, PREFIX_BASE, D)
    assert sum(k.startswith("net.blocks.1.") for k in layout) == 20


def test_pos_embedder_only_from_the_40_block_generation() -> None:
    assert not any("pos_embedder" in k for k in checkpoint_layout(ANIMA_2B, PREFIX_BASE, D))
    layout = checkpoint_layout(ANIMA_2_9B, PREFIX_BASE, D)
    assert layout["net.pos_embedder.seq"] == (D.pos_seq,)
    assert layout["net.pos_embedder.dim_spatial_range"] == (D.pos_spatial,)
    assert layout["net.pos_embedder.dim_temporal_range"] == (D.pos_temporal,)


def test_pos_embedder_can_be_forced() -> None:
    assert "net.pos_embedder.seq" in checkpoint_layout(3, PREFIX_BASE, D, pos_embedder=True)
    assert "net.pos_embedder.seq" not in checkpoint_layout(40, PREFIX_BASE, D, pos_embedder=False)


def test_checkpoint_shape_relations() -> None:
    layout = checkpoint_layout(1, "", D)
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
    layout = checkpoint_layout(1, "", D)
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
        checkpoint_layout(0, PREFIX_BASE, D)


# --- LoRA layout ----------------------------------------------------------------------------


def module_count(layout: dict[str, tuple[int, ...]], suffix: str) -> int:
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
    kohya = lora_layout(blocks, "kohya", modules, False, D)
    assert module_count(kohya, ".lora_down.weight") == count
    assert module_count(kohya, ".lora_up.weight") == count
    assert module_count(kohya, ".alpha") == count
    assert len(kohya) == 3 * count
    peft = lora_layout(blocks, "peft", modules, False, D)
    assert module_count(peft, ".lora_A.weight") == count
    assert module_count(peft, ".lora_B.weight") == count
    assert len(peft) == 2 * count
    assert not any(k.endswith("alpha") for k in peft)


def test_lora_text_encoder_adds_196_kohya_modules() -> None:
    plain = lora_layout(28, "kohya", "standard", False, D)
    with_te = lora_layout(28, "kohya", "standard", True, D)
    assert module_count(with_te, ".alpha") == 280 + 196
    assert len(with_te) - len(plain) == 196 * 3
    assert "lora_te_layers_27_self_attn_o_proj.lora_down.weight" in with_te
    assert "lora_te_layers_0_mlp_gate_proj.alpha" in with_te


def test_lora_text_encoder_is_kohya_only() -> None:
    with pytest.raises(ValueError, match="text encoder"):
        lora_layout(28, "peft", "standard", True, D)


def test_lora_key_names() -> None:
    kohya = lora_layout(1, "kohya", "with_adaln", False, D)
    assert "lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight" in kohya
    assert "lora_unet_blocks_0_adaln_modulation_self_attn_1.lora_up.weight" in kohya
    assert "lora_unet_blocks_0_mlp_layer1.alpha" in kohya
    peft = lora_layout(1, "peft", "with_adaln", False, D)
    assert "diffusion_model.blocks.0.cross_attn.k_proj.lora_A.weight" in peft
    assert "diffusion_model.blocks.0.adaln_modulation_mlp.2.lora_B.weight" in peft


def test_lora_alpha_is_a_scalar_and_rank_sets_the_inner_dimension() -> None:
    layout = lora_layout(1, "kohya", "standard", False, D, rank=3)
    assert layout["lora_unet_blocks_0_cross_attn_k_proj.alpha"] == ()
    assert layout["lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight"] == (3, T)
    assert layout["lora_unet_blocks_0_cross_attn_k_proj.lora_up.weight"] == (C, 3)


@pytest.mark.parametrize("blocks", [28, 40])
@pytest.mark.parametrize("modules", ["standard", "with_adaln"])
def test_every_unet_module_maps_onto_a_checkpoint_weight(blocks: int, modules: str) -> None:
    checkpoint = checkpoint_layout(blocks, PREFIX_BASE, D)
    kohya = lora_layout(blocks, "kohya", modules, False, D, rank=3)
    peft = lora_layout(blocks, "peft", modules, False, D, rank=3)
    mods = lora_modules(blocks, modules, False, D)
    assert len(mods) == module_count(kohya, ".alpha")
    for mod in mods:
        target = checkpoint[PREFIX_BASE + mod.path + ".weight"]
        assert target == (mod.out_dim, mod.in_dim)
        stem = "lora_unet_" + mod.path.replace(".", "_")
        assert kohya[stem + ".lora_down.weight"] == (3, target[1])
        assert kohya[stem + ".lora_up.weight"] == (target[0], 3)
        assert peft[f"diffusion_model.{mod.path}.lora_A.weight"] == (3, target[1])
        assert peft[f"diffusion_model.{mod.path}.lora_B.weight"] == (target[0], 3)


def test_text_encoder_modules_have_consistent_shapes() -> None:
    mods = [m for m in lora_modules(28, "standard", True, D) if m.text_encoder]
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
    layout = lora_layout(28, "kohya", "standard", True, D, rank=2)
    assert layout["lora_te_layers_3_mlp_down_proj.lora_down.weight"] == (2, i)
    assert layout["lora_te_layers_3_mlp_down_proj.lora_up.weight"] == (h, 2)


def test_lora_layout_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError, match="format"):
        lora_layout(1, "lycoris", "standard", False, D)
    with pytest.raises(ValueError, match="module set"):
        lora_layout(1, "kohya", "everything", False, D)
    with pytest.raises(ValueError, match="rank"):
        lora_layout(1, "kohya", "standard", False, D, rank=0)
    with pytest.raises(ValueError, match="blocks"):
        lora_layout(0, "kohya", "standard", False, D)


# --- encode_values --------------------------------------------------------------------------


def test_encode_zeros() -> None:
    import random

    assert encode_values("BF16", 3, "zeros", random.Random(0)) == bytes(6)
    assert encode_values("F32", 2, "zeros", random.Random(0)) == bytes(8)


def test_encode_random_sizes_and_range() -> None:
    import random

    for dtype, size in (("BF16", 2), ("F16", 2), ("F32", 4)):
        raw = encode_values(dtype, 50, "random", random.Random(1))
        assert len(raw) == 50 * size
        assert any(raw)
    values = decode_bf16(encode_values("BF16", 200, "random", random.Random(2)))
    assert all(abs(v) <= 0.25 for v in values)
    assert len({round(v, 6) for v in values}) > 20


def test_encode_f32_is_little_endian() -> None:
    import random

    raw = encode_values("F32", 10, "random", random.Random(3))
    assert all(abs(v) <= 0.25 for v in struct.unpack("<10f", raw))


def test_encode_bf16_is_the_top_half_of_float32() -> None:
    import random

    rng = random.Random(7)
    expected = [random.Random(7).uniform(-0.25, 0.25) for _ in range(1)]
    raw = encode_values("BF16", 1, "random", rng)
    top = struct.pack("<f", expected[0])[2:]
    assert raw == top


def test_encode_rejects_unknown_input() -> None:
    import random

    with pytest.raises(ValueError, match="dtype"):
        encode_values("I8", 1, "zeros", random.Random(0))
    with pytest.raises(ValueError, match="values"):
        encode_values("BF16", 1, "ones", random.Random(0))


# --- writers --------------------------------------------------------------------------------


def test_write_checkpoint_roundtrip(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=ANIMA_2B)
    header = read_header(path)
    assert len(header.tensors) == 685
    assert Counter(t.dtype for t in header.tensors.values()) == {"BF16": 685}
    assert {k: v.shape for k, v in header.tensors.items()} == checkpoint_layout(
        ANIMA_2B, PREFIX_BASE, D
    )
    assert dict(header.metadata) == {}


def test_write_checkpoint_prefix_dtype_and_metadata(tmp_path: Path) -> None:
    path = write_checkpoint(
        tmp_path / "c.safetensors",
        blocks=ANIMA_2_9B,
        prefix=PREFIX_AESTHETIC,
        dtype="F32",
        metadata={"format": "pt"},
    )
    header = read_header(path)
    assert len(header.tensors) == 928
    assert all(k.startswith(PREFIX_AESTHETIC) for k in header.tensors)
    assert {t.dtype for t in header.tensors.values()} == {"F32"}
    assert dict(header.metadata) == {"format": "pt"}


def test_write_checkpoint_zeros_are_zero(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=1)
    assert not any(path.read_bytes()[8 + read_header(path).header_size :])


def test_write_checkpoint_returns_the_path_and_leaves_no_partial(tmp_path: Path) -> None:
    path = tmp_path / "c.safetensors"
    assert write_checkpoint(path, blocks=1) == path
    assert [p.name for p in tmp_path.iterdir()] == ["c.safetensors"]


def test_random_values_are_deterministic_and_finite(tmp_path: Path) -> None:
    a = write_checkpoint(tmp_path / "a.safetensors", blocks=1, values="random", seed=5)
    b = write_checkpoint(tmp_path / "b.safetensors", blocks=1, values="random", seed=5)
    c = write_checkpoint(tmp_path / "c.safetensors", blocks=1, values="random", seed=6)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()
    header = read_header(a)
    data = a.read_bytes()[8 + header.header_size :]
    values = decode_bf16(data)
    assert any(values)
    assert all(v == v and abs(v) < 1.0 for v in values)  # no NaN, no Inf


def test_random_f32_checkpoint_is_finite(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "a.safetensors", blocks=1, values="random", dtype="F32")
    header = read_header(path)
    data = path.read_bytes()[8 + header.header_size :]
    values = struct.unpack(f"<{len(data) // 4}f", data)
    assert all(v == v and abs(v) < 1.0 for v in values)


def test_write_lora_kohya_defaults(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=2)
    header = read_header(path)
    assert {k: v.shape for k, v in header.tensors.items()} == lora_layout(
        2, "kohya", "standard", False, D, rank=2
    )
    assert {t.dtype for t in header.tensors.values()} == {"BF16"}
    meta = dict(header.metadata)
    assert meta["ss_network_module"] == "networks.lora_anima"
    assert meta["ss_network_dim"] == "2"
    assert meta["ss_network_alpha"] == "2"
    assert meta["ss_base_model_version"] == "anima"
    # Default alpha equals the rank.
    assert decode_bf16(tensor_bytes(path, "lora_unet_blocks_0_mlp_layer1.alpha")) == [2.0]


def test_write_lora_kohya_alpha_value_dtype_and_metadata(tmp_path: Path) -> None:
    path = write_lora(
        tmp_path / "l.safetensors",
        blocks=1,
        rank=4,
        alpha=1.5,
        alpha_dtype="F32",
        metadata={"ss_network_dim": "99", "extra": "yes"},
        values="random",
        seed=1,
    )
    header = read_header(path)
    assert header.tensors["lora_unet_blocks_0_mlp_layer1.alpha"].dtype == "F32"
    assert header.tensors["lora_unet_blocks_0_mlp_layer1.lora_up.weight"].dtype == "BF16"
    assert struct.unpack("<f", tensor_bytes(path, "lora_unet_blocks_0_mlp_layer1.alpha")) == (1.5,)
    meta = dict(header.metadata)
    assert meta["ss_network_dim"] == "99"  # caller metadata wins
    assert meta["ss_network_alpha"] == "1.5"
    assert meta["extra"] == "yes"


def test_write_lora_peft_has_no_alpha_tensor(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "p.safetensors", blocks=1, fmt="peft", modules="with_adaln")
    header = read_header(path)
    assert len(header.tensors) == 16 * 2
    assert not any("alpha" in k for k in header.tensors)
    assert dict(header.metadata) == {}


def test_write_lora_peft_alpha_goes_to_metadata(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "p.safetensors", blocks=1, fmt="peft", alpha=16)
    assert dict(read_header(path).metadata) == {"ss_network_alpha": "16"}


def test_write_lora_with_text_encoder(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=1, text_encoder=True)
    header = read_header(path)
    assert len(header.tensors) == (10 + 196) * 3


def test_write_lora_is_deterministic(tmp_path: Path) -> None:
    a = write_lora(tmp_path / "a.safetensors", blocks=1, values="random", seed=3)
    b = write_lora(tmp_path / "b.safetensors", blocks=1, values="random", seed=3)
    c = write_lora(tmp_path / "c.safetensors", blocks=1, values="random", seed=4)
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()


def test_random_lora_up_and_down_are_not_zero(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "a.safetensors", blocks=1, values="random", seed=1)
    for suffix in ("lora_down", "lora_up"):
        raw = tensor_bytes(path, f"lora_unet_blocks_0_mlp_layer2.{suffix}.weight")
        assert any(decode_bf16(raw))
