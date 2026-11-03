"""M1.4 part C: convert_lora_format renames the tensors of a LoRA between kohya and PEFT."""

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest

import anima_merger.core.io_write as io_write_module
from anima_merger.core.arch import build_profile, lora_generation
from anima_merger.core.atomic_file import SafeWriteError
from anima_merger.core.io import read_header
from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_format import (
    IdentifiedLora,
    LoraFormatError,
    LoraNotConvertible,
    identify_lora,
)
from anima_merger.core.lora_format.convert import convert_lora_format
from tests.st_files import write_safetensors
from tests.synthetic import LoraFormat, ModuleSet, write_checkpoint, write_lora
from tests.unit.conversion_helpers import names_in_dir, reference_tensors, stored
from tests.unit.lora_convert_helpers import (
    convert,
    identified,
    kohya_lora,
    peft_lora,
    with_alpha,
    without_alpha,
)

# --- PEFT -> kohya: renames only ----------------------------------------------------------


def test_peft_to_kohya_renames_and_copies_every_tensor_byte_for_byte(tmp_path: Path) -> None:
    source = peft_lora(tmp_path / "peft.safetensors", dtype="BF16", metadata={"note": "x"})
    result, dest = convert(source, "kohya.safetensors", "kohya")

    before = identified(source).parsed
    after = identified(dest).parsed
    assert after.file_format == "kohya"
    assert result.path == dest
    assert result.warnings == ()
    old, new = stored(source), stored(dest)
    assert len(new) == len(old)  # no alpha tensor is added
    assert not any(key.endswith(".alpha") for key in new)
    renamed = {}
    for m_old, m_new in zip(before.modules, after.modules, strict=True):
        assert m_old.target.module == m_new.target.module
        renamed[m_old.down_key] = m_new.down_key
        renamed[m_old.up_key] = m_new.up_key
        assert m_new.down_key == f"{m_new.target.kohya_name}.lora_down.weight"
        assert m_new.up_key == f"{m_new.target.kohya_name}.lora_up.weight"
    assert [renamed[key] for key in old] == list(new)  # same order, new names
    assert [value for value in new.values()] == [old[key] for key in old]  # dtype, shape, bytes
    assert dict(read_header(dest).metadata) == dict(read_header(source).metadata)
    assert all(m.alpha_source == "rank" for m in after.modules)  # scale 1 as in the PEFT file


def test_a_peft_alpha_is_kept_renamed_byte_for_byte(tmp_path: Path) -> None:
    plain = peft_lora(tmp_path / "plain.safetensors", dtype="F32")
    source = with_alpha(plain, tmp_path / "peft.safetensors", alpha=1.5)
    _, dest = convert(source, "kohya.safetensors", "kohya")

    modules = identified(dest).parsed.modules
    assert all(m.alpha_key == f"{m.target.kohya_name}.alpha" for m in modules)
    assert all(m.alpha == 1.5 and m.alpha_source == "tensor" for m in modules)
    new = stored(dest)
    assert all(new[m.alpha_key or ""] == ("F32", (), b"\x00\x00\xc0\x3f") for m in modules)


@pytest.mark.parametrize("modules", ["standard", "with_adaln"])
@pytest.mark.parametrize("blocks", [28, 40])
def test_peft_to_kohya_for_other_generations_and_adaln_modules(
    tmp_path: Path, blocks: int, modules: ModuleSet
) -> None:
    source = write_lora(
        tmp_path / "peft.safetensors", blocks=blocks, fmt="peft", modules=modules, values="random"
    )
    _, dest = convert(source, "kohya.safetensors", "kohya")
    verdict = identified(dest)
    assert verdict.generation.blocks == blocks
    assert verdict.parsed.file_format == "kohya"
    assert ("adaln" in verdict.parsed.components) == (modules == "with_adaln")
    expected = len(identified(source).parsed.modules)
    assert len(verdict.parsed.modules) == expected


def test_names_come_from_the_profile_tables(tmp_path: Path) -> None:
    source = peft_lora(tmp_path / "peft.safetensors")
    _, dest = convert(source, "kohya.safetensors", "kohya")
    profile = build_profile(lora_generation())
    expected = {f"{t.kohya_name}.lora_down.weight" for t in profile.lora_targets.values()}
    assert {key for key in stored(dest) if key.endswith("lora_down.weight")} <= expected


# --- reading the output with other readers ------------------------------------------------


@pytest.mark.parametrize(("fmt", "other"), [("peft", "kohya"), ("kohya", "peft")])
def test_the_output_is_read_by_the_reference_library(
    tmp_path: Path, fmt: LoraFormat, other: LoraFormat
) -> None:
    source = write_lora(
        tmp_path / "a.safetensors",
        blocks=28,
        fmt=fmt,
        values="random",
        dtype="F16",
    )
    _, dest = convert(source, "b.safetensors", other)
    reference = reference_tensors(dest)
    assert set(reference) == set(stored(dest))
    assert all(tensor.dtype.is_floating_point for tensor in reference.values())
    assert identified(dest).parsed.file_format == other


# --- what is refused ----------------------------------------------------------------------


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_converting_to_the_format_the_file_has_is_refused(tmp_path: Path, fmt: str) -> None:
    source = write_lora(tmp_path / "a.safetensors", blocks=28, fmt=fmt)  # type: ignore[arg-type]
    with pytest.raises(LoraNotConvertible) as caught:
        convert(source, "b.safetensors", fmt)  # type: ignore[arg-type]
    assert str(source) in str(caught.value)
    assert f"already in the {fmt} format" in str(caught.value)
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_a_checkpoint_is_not_a_lora(tmp_path: Path) -> None:
    source = write_checkpoint(tmp_path / "ckpt.safetensors", blocks=28)
    verdict = identify_lora(read_header(source))
    with pytest.raises(LoraNotConvertible) as caught:
        convert(source, "b.safetensors", "peft")
    assert not isinstance(verdict, IdentifiedLora)
    assert str(verdict.error) in str(caught.value)
    assert isinstance(caught.value, LoraFormatError)
    assert names_in_dir(tmp_path) == ["ckpt.safetensors"]


def test_a_lora_of_another_type_is_refused_with_the_verdict_message(tmp_path: Path) -> None:
    source = write_safetensors(
        tmp_path / "loha.safetensors", {"lora_unet_blocks_0_x.hada_w1_a": ("F32", (2, 2))}
    )
    verdict = identify_lora(read_header(source))
    with pytest.raises(LoraNotConvertible) as caught:
        convert(source, "b.safetensors", "peft")
    assert str(verdict.error) == str(caught.value)  # type: ignore[union-attr]


def test_a_lora_of_a_generation_that_is_not_supported_is_refused(tmp_path: Path) -> None:
    source = write_lora(tmp_path / "big.safetensors", blocks=60, fmt="peft")
    with pytest.raises(LoraNotConvertible, match="block"):
        convert(source, "b.safetensors", "kohya")
    assert names_in_dir(tmp_path) == ["big.safetensors"]


def test_a_text_encoder_part_is_refused_for_peft_with_why_and_what_to_do(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "te.safetensors", text_encoder=True)
    with pytest.raises(LoraNotConvertible) as caught:
        convert(source, "b.safetensors", "peft")
    text = str(caught.value)
    assert str(source) in text
    assert "text encoder" in text
    assert "silently" in text  # dropping it would change the effect without a word
    assert "kohya" in text  # what to do: keep the kohya file
    assert names_in_dir(tmp_path) == ["te.safetensors"]


# --- jobs ---------------------------------------------------------------------------------


def test_progress_cancel_and_nothing_left_behind(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors")
    calls: list[tuple[int, int]] = []
    _, dest = convert(source, "b.safetensors", "peft", progress=lambda d, t: calls.append((d, t)))
    assert calls and calls[-1][0] == calls[-1][1] > 0

    seen = {"n": 0}

    def cancel() -> bool:
        seen["n"] += 1
        return seen["n"] > 2

    with pytest.raises(Cancelled):
        convert(source, "c.safetensors", "peft", cancel=cancel)
    assert names_in_dir(tmp_path) == ["a.safetensors", dest.name]


def test_a_source_that_ends_early_leaves_nothing_behind(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors")
    header = read_header(source)
    source.write_bytes(source.read_bytes()[:-50])
    with pytest.raises(Exception, match="changed"):
        convert_lora_format(header, tmp_path / "b.safetensors", "peft", protected=[source])
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_the_source_is_never_the_destination_and_an_existing_file_is_kept(tmp_path: Path) -> None:
    source = kohya_lora(tmp_path / "a.safetensors")
    with pytest.raises(SafeWriteError):
        convert_lora_format(read_header(source), source, "peft", protected=[source])
    taken = tmp_path / "b.safetensors"
    taken.write_bytes(b"mine")
    with pytest.raises(SafeWriteError):
        convert(source, "b.safetensors", "peft")
    assert taken.read_bytes() == b"mine"


def test_tensors_are_handed_to_the_writer_lazily(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = kohya_lora(tmp_path / "a.safetensors")
    captured: dict[str, object] = {}
    real = io_write_module.write_safetensors

    def spy(dest: Path, plan: object, tensors: Iterator[object], **kwargs: object) -> Path:
        captured["tensors"] = tensors
        return real(dest, plan, tensors, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("anima_merger.core.lora_format.convert.write_safetensors", spy)
    convert(source, "b.safetensors", "peft")
    assert isinstance(captured["tensors"], Iterator)


def test_the_result_is_immutable(tmp_path: Path) -> None:
    result, _ = convert(peft_lora(tmp_path / "a.safetensors"), "b.safetensors", "kohya")
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.warnings = ()  # type: ignore[misc]


def test_a_kohya_file_without_alpha_tensors_converts_to_peft_untouched(tmp_path: Path) -> None:
    full = kohya_lora(tmp_path / "full.safetensors", dtype="BF16", alpha=1.0)
    source = without_alpha(full, tmp_path / "noalpha.safetensors")
    result, dest = convert(source, "peft.safetensors", "peft")
    assert result.warnings == ()
    assert list(stored(dest).values()) == list(stored(source).values())
