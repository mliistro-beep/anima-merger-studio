"""M1.7 part A: remap_lora moves the blocks of a LoRA to a larger generation, renaming only."""

import dataclasses
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from tests.synthetic import LoraFormat, ModuleSet, write_lora
from tests.unit.conversion_helpers import reference_tensors, stored
from tests.unit.remap_helpers import expected_name, identified, remap


@pytest.mark.parametrize("modules", ["standard", "with_adaln"])
@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize(("source", "target"), [(28, 40), (28, 52), (40, 52)])
def test_names_follow_the_manifest_and_bytes_order_dtypes_stay(
    tmp_path: Path, fmt: LoraFormat, modules: ModuleSet, source: int, target: int
) -> None:
    lora = write_lora(
        tmp_path / "a.safetensors",
        blocks=source,
        fmt=fmt,
        modules=modules,
        values="random",
        seed=5,
        dtype="BF16",
    )
    result, dest = remap(lora, "b.safetensors", target)

    old, new = stored(lora), stored(dest)
    assert list(new) == [expected_name(key, source, target) for key in old]
    assert list(new.values()) == list(old.values())  # dtype, shape and bytes, in source order
    assert (result.source_blocks, result.target_blocks) == (source, target)
    assert result.path == dest


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_the_output_is_a_lora_of_the_target_generation(tmp_path: Path, fmt: LoraFormat) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28, fmt=fmt, values="random")
    _, dest = remap(lora, "b.safetensors", 52)
    verdict = identified(dest)
    assert verdict.generation.blocks == 52
    assert verdict.parsed.file_format == fmt
    assert len(verdict.parsed.modules) == len(identified(lora).parsed.modules)
    assert set(reference_tensors(dest)) == set(stored(dest))


def test_alpha_tensors_move_with_their_module(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28, alpha=1.0, dtype="F32")
    _, dest = remap(lora, "b.safetensors", 40)
    modules = identified(dest).parsed.modules
    assert all(m.alpha_key == f"{m.target.kohya_name}.alpha" for m in modules)
    assert all(m.alpha == 1.0 and m.alpha_source == "tensor" for m in modules)


def test_the_result_is_immutable(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    result, _ = remap(lora, "b.safetensors", 40)
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.warnings = ()  # type: ignore[misc]
    assert read_header(result.path).tensors


def test_the_text_encoder_part_keeps_its_names_and_bytes(tmp_path: Path) -> None:
    lora = write_lora(
        tmp_path / "a.safetensors", blocks=28, text_encoder=True, values="random", seed=8
    )
    _, dest = remap(lora, "b.safetensors", 40)
    old, new = stored(lora), stored(dest)
    kept = [key for key in old if key.startswith("lora_te_")]
    assert kept
    assert all(new[key] == old[key] for key in kept)
    assert identified(dest).parsed.text_encoder_modules
