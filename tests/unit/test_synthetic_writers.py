"""Writers of the synthetic generator: files on disk read back through read_header."""

import struct
from collections import Counter
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from tests.synthetic import (
    ANIMA_2_9B,
    ANIMA_2B,
    PREFIX_AESTHETIC,
    TINY_DIMS,
    checkpoint_layout,
    lora_layout,
    write_checkpoint,
    write_lora,
)
from tests.unit.synthetic_helpers import decode_bf16, tensor_bytes

D = TINY_DIMS


def bf16_truncate(value: float) -> float:
    """The BF16 value of `value`: the float32 with its low 16 bits cleared."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0] & 0xFFFF0000
    return float(struct.unpack("<f", struct.pack("<I", bits))[0])


# --- checkpoints ----------------------------------------------------------------------------


def test_write_checkpoint_roundtrip(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=ANIMA_2B)
    header = read_header(path)
    assert len(header.tensors) == 685
    assert Counter(t.dtype for t in header.tensors.values()) == {"BF16": 685}
    assert {k: v.shape for k, v in header.tensors.items()} == dict(checkpoint_layout(ANIMA_2B))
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


def test_write_checkpoint_needs_an_explicit_generation_for_other_block_counts(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="pos_embedder"):
        write_checkpoint(tmp_path / "c.safetensors", blocks=3)
    assert not list(tmp_path.iterdir())


def test_write_checkpoint_pos_embedder_choice(tmp_path: Path) -> None:
    with_pos = write_checkpoint(tmp_path / "a.safetensors", blocks=3, pos_embedder=True)
    without = write_checkpoint(tmp_path / "b.safetensors", blocks=3, pos_embedder=False)
    assert "net.pos_embedder.seq" in read_header(with_pos).tensors
    assert "net.pos_embedder.seq" not in read_header(without).tensors


def test_write_checkpoint_zeros_are_zero(tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "c.safetensors", blocks=1, pos_embedder=False)
    assert not any(path.read_bytes()[8 + read_header(path).header_size :])


def test_write_checkpoint_returns_its_path_and_writes_exactly_one_file(tmp_path: Path) -> None:
    path = tmp_path / "c.safetensors"
    assert write_checkpoint(path, blocks=1, pos_embedder=False) == path
    assert [p.name for p in tmp_path.iterdir()] == ["c.safetensors"]


def test_random_values_are_deterministic_and_finite(tmp_path: Path) -> None:
    kwargs = {"blocks": 1, "pos_embedder": False, "values": "random"}
    a = write_checkpoint(tmp_path / "a.safetensors", seed=5, **kwargs)  # type: ignore[arg-type]
    b = write_checkpoint(tmp_path / "b.safetensors", seed=5, **kwargs)  # type: ignore[arg-type]
    c = write_checkpoint(tmp_path / "c.safetensors", seed=6, **kwargs)  # type: ignore[arg-type]
    assert a.read_bytes() == b.read_bytes()
    assert a.read_bytes() != c.read_bytes()
    header = read_header(a)
    values = decode_bf16(a.read_bytes()[8 + header.header_size :])
    assert any(values)
    assert all(v == v and abs(v) < 1.0 for v in values)  # no NaN, no Inf


def test_random_f32_checkpoint_is_finite(tmp_path: Path) -> None:
    path = write_checkpoint(
        tmp_path / "a.safetensors", blocks=1, pos_embedder=False, values="random", dtype="F32"
    )
    data = path.read_bytes()[8 + read_header(path).header_size :]
    values = struct.unpack(f"<{len(data) // 4}f", data)
    assert all(v == v and abs(v) < 1.0 for v in values)


# --- LoRAs ----------------------------------------------------------------------------------


def test_write_lora_kohya_defaults(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=2)
    header = read_header(path)
    assert {k: v.shape for k, v in header.tensors.items()} == dict(lora_layout(2))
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
        rank=1,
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


@pytest.mark.parametrize(
    ("alpha", "text"),
    [(2, "2"), (2.0, "2"), (16, "16"), (0, "0"), (1.5, "1.5"), (0.1, "0.1"), (1 / 3, repr(1 / 3))],
)
def test_metadata_alpha_round_trips(tmp_path: Path, alpha: float, text: str) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=1, alpha=alpha)
    written = dict(read_header(path).metadata)["ss_network_alpha"]
    assert written == text
    assert float(written) == alpha


def test_tensor_alpha_is_bf16_truncated_while_metadata_keeps_full_precision(
    tmp_path: Path,
) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=1, alpha=0.1)
    stored = decode_bf16(tensor_bytes(path, "lora_unet_blocks_0_mlp_layer1.alpha"))
    assert stored == [bf16_truncate(0.1)]
    assert stored != [0.1]
    assert dict(read_header(path).metadata)["ss_network_alpha"] == "0.1"


def test_write_lora_rejects_a_non_finite_alpha(tmp_path: Path) -> None:
    for fmt in ("kohya", "peft"):
        with pytest.raises(ValueError, match="finite"):
            write_lora(tmp_path / "l.safetensors", blocks=1, fmt=fmt, alpha=float("nan"))


def test_write_lora_peft_has_no_alpha_tensor(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "p.safetensors", blocks=1, fmt="peft", modules="with_adaln")
    header = read_header(path)
    assert len(header.tensors) == 16 * 2
    assert not any("alpha" in k for k in header.tensors)
    assert dict(header.metadata) == {}


def test_write_lora_peft_alpha_goes_to_metadata(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "p.safetensors", blocks=1, fmt="peft", alpha=16)
    assert dict(read_header(path).metadata) == {"ss_network_alpha": "16"}


def test_write_lora_peft_refuses_alpha_dtype(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="alpha_dtype"):
        write_lora(tmp_path / "p.safetensors", blocks=1, fmt="peft", alpha_dtype="F32")
    assert not list(tmp_path.iterdir())


def test_write_lora_with_text_encoder(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=1, text_encoder=True)
    assert len(read_header(path).tensors) == (10 + 196) * 3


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


def test_alpha_tensor_is_found_by_its_scalar_shape_not_by_its_name(tmp_path: Path) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=1, alpha=3)
    header = read_header(path)
    scalars = [k for k, t in header.tensors.items() if t.shape == ()]
    assert len(scalars) == 10
    assert all(decode_bf16(tensor_bytes(path, k)) == [3.0] for k in scalars)
