"""M1.4 part C: the numbers. Round trips between kohya and PEFT and the baking of the scale."""

import struct
from pathlib import Path

import numpy as np
import pytest
import torch

from anima_merger.core.io import read_header
from anima_merger.core.lora_format import LoraNotConvertible
from anima_merger.core.precision import PrecisionOverflow
from tests.synthetic import Dtype
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored
from tests.unit.lora_convert_helpers import (
    UNIT_ROUNDING,
    convert,
    effective_updates,
    identified,
    kohya_lora,
    magnitude_bound,
    peft_lora,
    poke,
    rewrite,
    with_alpha,
)

TORCH_DTYPES = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}


def as_float32(dtype: str, raw: bytes) -> torch.Tensor:
    return torch.frombuffer(bytearray(raw), dtype=TORCH_DTYPES[dtype]).to(torch.float32)


# --- PEFT -> kohya -> PEFT ----------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_peft_to_kohya_to_peft_gives_back_names_order_dtypes_bytes_and_metadata(
    tmp_path: Path, dtype: Dtype
) -> None:
    source = peft_lora(tmp_path / "a.safetensors", dtype=dtype, metadata={"note": "n"})
    _, middle = convert(source, "b.safetensors", "kohya")
    _, back = convert(middle, "c.safetensors", "peft")

    assert stored(back) == stored(source)  # dict equality, then the order explicitly
    assert list(stored(back)) == list(stored(source))
    assert dict(read_header(back).metadata) == dict(read_header(source).metadata)


def test_the_file_bytes_depend_on_how_the_source_formatted_its_header(tmp_path: Path) -> None:
    # The test writer separates the JSON with ", " and ": "; ours writes it compactly. The tensor
    # data is identical, the file is not, unless the source came from our own writer.
    source = peft_lora(tmp_path / "a.safetensors")
    _, middle = convert(source, "b.safetensors", "kohya")
    _, back = convert(middle, "c.safetensors", "peft")

    header_a, header_c = read_header(source), read_header(back)
    data_a = source.read_bytes()[8 + header_a.header_size :]
    data_c = back.read_bytes()[8 + header_c.header_size :]
    assert data_a == data_c
    assert source.read_bytes() != back.read_bytes()

    _, middle2 = convert(back, "d.safetensors", "kohya")
    _, back2 = convert(middle2, "e.safetensors", "peft")
    assert back2.read_bytes() == back.read_bytes()  # from our own writer: identical bytes too


# --- kohya -> PEFT -> kohya ---------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
@pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0, 2.0, 4.0, 8.0])  # rank 2: alpha 2 is scale 1
def test_kohya_to_peft_to_kohya_keeps_the_effective_update(
    tmp_path: Path, dtype: Dtype, alpha: float
) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype=dtype, alpha=alpha)
    _, peft = convert(source, "b.safetensors", "peft")
    _, back = convert(peft, "c.safetensors", "kohya")

    original = effective_updates(source)
    bound = magnitude_bound(source)
    for path in (peft, back):
        updates = effective_updates(path)
        assert set(updates) == set(original)
        for module, expected in original.items():
            error = (updates[module] - expected).abs()
            # each stored value is off by at most half a unit in the last place: the update is
            # off by that fraction of |up| @ |down| * scale (scale 0 gives exactly zero)
            limit = 2 * UNIT_ROUNDING[dtype] * bound[module] + 1e-30
            assert bool((error <= limit).all()), (module, float(error.max()))


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_peft_with_an_alpha_keeps_its_effect_through_kohya_and_back(
    tmp_path: Path, dtype: Dtype
) -> None:
    plain = peft_lora(tmp_path / "plain.safetensors", dtype=dtype)
    source = with_alpha(plain, tmp_path / "a.safetensors", alpha=1.0)  # rank 2: scale 0.5
    _, kohya = convert(source, "b.safetensors", "kohya")
    _, back = convert(kohya, "c.safetensors", "peft")

    original = effective_updates(source)
    assert all(m.scale == 0.5 for m in identified(kohya).parsed.modules)
    for path in (kohya, back):
        for module, expected in effective_updates(path).items():
            assert torch.allclose(expected, original[module], rtol=0.02, atol=1e-6)
    assert not any(key.endswith(".alpha") for key in stored(back))  # baked, no alpha tensor


# --- the baking in detail -----------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_kohya_to_peft_bakes_the_scale_into_up_and_copies_down(
    tmp_path: Path, dtype: Dtype
) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype=dtype, alpha=3.0)  # rank 2: scale 1.5
    result, dest = convert(source, "b.safetensors", "peft")

    before, after = identified(source).parsed, identified(dest).parsed
    assert after.file_format == "peft"
    assert all(m.alpha_key is None and m.alpha_source == "rank" for m in after.modules)
    old, new = stored(source), stored(dest)
    for m_old, m_new in zip(before.modules, after.modules, strict=True):
        assert new[m_new.down_key] == old[m_old.down_key]  # byte for byte
        up_dtype, up_shape, up_raw = old[m_old.up_key]
        expected = (as_float32(up_dtype, up_raw) * 1.5).to(TORCH_DTYPES[dtype])
        got = new[m_new.up_key]
        assert (got[0], got[1]) == (up_dtype, up_shape)
        assert got[2] == expected.view(torch.uint8).numpy().tobytes()
    assert len(new) == len(old) - len(before.modules)  # the alpha tensors are gone
    assert len(result.warnings) == 1
    assert "multiplied" in result.warnings[0]
    assert "not the same bytes" in result.warnings[0]


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_a_power_of_two_scale_bakes_exactly_in_every_dtype(tmp_path: Path, dtype: Dtype) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype=dtype, alpha=8.0)  # rank 2: scale 4
    _, dest = convert(source, "b.safetensors", "peft")
    baked, original = effective_updates(dest), effective_updates(source)
    assert baked.keys() == original.keys()
    for module, expected in original.items():
        assert torch.equal(baked[module], expected)


def test_alpha_zero_gives_a_zero_up_matrix_with_the_same_effect(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="F32", alpha=0.0)
    _, dest = convert(source, "b.safetensors", "peft")
    after = identified(dest).parsed
    tensors = reference_tensors(dest)
    assert all(bool((tensors[m.up_key] == 0).all()) for m in after.modules)
    assert all(bool((u == 0).all()) for u in effective_updates(source).values())
    assert all(bool((u == 0).all()) for u in effective_updates(dest).values())


def test_scale_one_copies_up_byte_for_byte_and_keeps_the_metadata_alpha(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="BF16", alpha=2.0)  # = rank
    result, dest = convert(source, "b.safetensors", "peft")
    old, new = stored(source), stored(dest)
    assert [raw for raw in new.values()] == [old[key] for key in old if not key.endswith(".alpha")]
    assert result.warnings == ()
    assert dict(read_header(dest).metadata) == dict(read_header(source).metadata)
    assert read_header(dest).metadata["ss_network_alpha"] == "2"


def test_baking_removes_the_metadata_alpha_and_keeps_the_rest(tmp_path: Path) -> None:
    source = kohya_lora(
        tmp_path / "a.safetensors", dtype="BF16", alpha=4.0, metadata={"note": "kept"}
    )
    original = dict(read_header(source).metadata)
    assert original["ss_network_alpha"] == "4"
    _, dest = convert(source, "b.safetensors", "peft")
    expected = {k: v for k, v in original.items() if k != "ss_network_alpha"}
    assert dict(read_header(dest).metadata) == expected
    assert expected["note"] == "kept"


def test_peft_to_kohya_leaves_the_metadata_alpha_alone(tmp_path: Path) -> None:
    source = peft_lora(tmp_path / "a.safetensors", alpha=4.0)
    assert read_header(source).metadata["ss_network_alpha"] == "4"
    _, dest = convert(source, "b.safetensors", "kohya")
    assert dict(read_header(dest).metadata) == dict(read_header(source).metadata)


def test_a_lora_without_any_alpha_never_bakes(tmp_path: Path) -> None:
    source = peft_lora(tmp_path / "a.safetensors", dtype="F16")
    _, kohya = convert(source, "b.safetensors", "kohya")
    _, back = convert(kohya, "c.safetensors", "peft")
    assert stored(back) == stored(source)


# --- typed buffers: the stored bytes are really little-endian ------------------------------


def test_baked_values_are_little_endian_in_the_file(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="F16", alpha=4.0)  # scale 2
    _, dest = convert(source, "b.safetensors", "peft")
    after = identified(dest).parsed
    old, new = stored(source), stored(dest)
    for m_old, m_new in zip(identified(source).parsed.modules, after.modules, strict=True):
        raw = new[m_new.up_key][2]
        source_up = np.frombuffer(old[m_old.up_key][2], dtype="<f2")
        typed = np.frombuffer(raw, dtype="<f2")  # explicit little-endian typed view
        assert np.array_equal(typed.astype(np.float32), source_up.astype(np.float32) * 2)
        assert list(struct.unpack(f"<{typed.size}e", raw)) == typed.astype(np.float64).tolist()


def test_baked_bf16_values_are_little_endian_in_the_file(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="BF16", alpha=4.0)
    _, dest = convert(source, "b.safetensors", "peft")
    new_module = identified(dest).parsed.modules[0]
    old_module = identified(source).parsed.modules[0]
    raw = stored(dest)[new_module.up_key][2]
    widened = b"".join(b"\x00\x00" + raw[i : i + 2] for i in range(0, len(raw), 2))
    typed = np.frombuffer(widened, dtype="<f4")
    source_raw = stored(source)[old_module.up_key][2]
    source_wide = b"".join(
        b"\x00\x00" + source_raw[i : i + 2] for i in range(0, len(source_raw), 2)
    )
    assert np.array_equal(typed, np.frombuffer(source_wide, dtype="<f4") * 2)


# --- limits -------------------------------------------------------------------------------


def test_a_baked_value_that_overflows_fp16_is_refused_naming_the_tensor(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors", dtype="F16", alpha=4.0)  # scale 2
    module = identified(source).parsed.modules[0]
    poke(source, module.up_key, 0, struct.pack("<e", 60000.0))
    with pytest.raises(PrecisionOverflow) as caught:
        convert(source, "b.safetensors", "peft")
    assert module.up_key in str(caught.value)
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def retype_up_as_f64(source: Path, dest: Path) -> Path:
    def change(
        name: str, dtype: str, shape: tuple[int, ...], raw: bytes
    ) -> tuple[str, str, tuple[int, ...], bytes]:
        if not name.endswith("lora_up.weight"):
            return name, dtype, shape, raw
        values = np.frombuffer(raw, dtype="<f4").astype("<f8")
        return name, "F64", shape, values.tobytes()

    return rewrite(source, dest, change)


def test_an_up_matrix_that_cannot_be_baked_in_its_dtype_is_refused_with_what_to_do(
    tmp_path: Path,
) -> None:
    source = retype_up_as_f64(
        kohya_lora(tmp_path / "a.safetensors", dtype="F32", alpha=4.0), tmp_path / "f64.safetensors"
    )
    with pytest.raises(LoraNotConvertible) as caught:
        convert(source, "b.safetensors", "peft")
    assert "F64" in str(caught.value)
    assert "precision" in str(caught.value)
    assert "b.safetensors" not in names_in_dir(tmp_path)


def test_an_up_matrix_in_f64_is_copied_when_there_is_nothing_to_bake(tmp_path: Path) -> None:
    source = retype_up_as_f64(
        kohya_lora(tmp_path / "a.safetensors", dtype="F32", alpha=2.0), tmp_path / "f64.safetensors"
    )
    _, dest = convert(source, "b.safetensors", "peft")
    assert identified(dest).parsed.file_format == "peft"
