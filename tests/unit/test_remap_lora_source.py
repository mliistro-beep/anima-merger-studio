"""M1.7 part A: which source generation is used, and what is refused before anything is written."""

from pathlib import Path

import pytest

from anima_merger.core.arch import CannotRemapDown, UnknownBlockCount
from anima_merger.core.io import read_header
from anima_merger.core.lora_format import identify_lora
from anima_merger.core.remap_errors import (
    InvalidSourceGeneration,
    LoraNotRemappable,
    NothingToRemap,
)
from tests.st_files import write_safetensors
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.conversion_helpers import names_in_dir, stored
from tests.unit.remap_helpers import expected_name, identified, remap


def only(path: Path) -> list[str]:
    return names_in_dir(path.parent)


def test_a_lora_that_touches_only_low_blocks_can_be_given_a_larger_source(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28, values="random")
    result, dest = remap(lora, "b.safetensors", 52, source_blocks=40)
    assert (result.source_blocks, result.target_blocks) == (40, 52)
    assert list(stored(dest)) == [expected_name(k, 40, 52) for k in stored(lora)]
    assert list(stored(dest)) != [expected_name(k, 28, 52) for k in stored(lora)]


def test_a_source_below_the_blocks_of_the_lora_is_refused(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=40)
    with pytest.raises(InvalidSourceGeneration) as caught:
        remap(lora, "b.safetensors", 52, source_blocks=28)
    text = str(caught.value)
    assert str(lora) in text
    assert "28" in text
    assert "40" in text
    assert only(lora) == ["a.safetensors"]


@pytest.mark.parametrize("source", [0, -28, 30, 53, True])
def test_an_unknown_source_block_count_is_refused(tmp_path: Path, source: int) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    with pytest.raises(InvalidSourceGeneration, match="28, 40, 52"):
        remap(lora, "b.safetensors", 52, source_blocks=source)
    assert only(lora) == ["a.safetensors"]


def test_the_same_generation_is_refused_as_nothing_to_do(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    with pytest.raises(NothingToRemap) as caught:
        remap(lora, "b.safetensors", 28)
    assert "nothing to do" in str(caught.value).lower()
    with pytest.raises(NothingToRemap):
        remap(lora, "c.safetensors", 40, source_blocks=40)
    assert only(lora) == ["a.safetensors"]


def test_a_smaller_target_is_cannot_remap_down(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=40)
    with pytest.raises(CannotRemapDown):
        remap(lora, "b.safetensors", 28)
    small = write_lora(tmp_path / "s.safetensors", blocks=28)
    with pytest.raises(CannotRemapDown):
        remap(small, "c.safetensors", 28 + 12, source_blocks=52)
    assert only(lora) == ["a.safetensors", "s.safetensors"]


def test_an_unknown_target_block_count_is_refused(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=28)
    with pytest.raises(UnknownBlockCount):
        remap(lora, "b.safetensors", 41)
    assert only(lora) == ["a.safetensors"]


def test_a_checkpoint_is_not_a_lora(tmp_path: Path) -> None:
    ckpt = write_checkpoint(tmp_path / "c.safetensors", blocks=28)
    verdict = identify_lora(read_header(ckpt))
    with pytest.raises(LoraNotRemappable) as caught:
        remap(ckpt, "b.safetensors", 40)
    assert str(verdict.error) == str(caught.value)  # type: ignore[union-attr]
    assert only(ckpt) == ["c.safetensors"]


def test_a_hostile_lora_with_blocks_past_every_generation_is_refused(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "big.safetensors", blocks=60)
    with pytest.raises(LoraNotRemappable, match="block"):
        remap(lora, "b.safetensors", 52)
    assert only(lora) == ["big.safetensors"]


def test_a_lora_with_stray_keys_is_refused(tmp_path: Path) -> None:
    clean = write_lora(tmp_path / "clean.safetensors", blocks=28)
    shapes = {k: (i.dtype, i.shape) for k, i in read_header(clean).tensors.items()}
    shapes["unrelated.weight"] = ("F32", (2, 2))
    lora = write_safetensors(tmp_path / "stray.safetensors", shapes)
    with pytest.raises(LoraNotRemappable, match="unrelated"):
        remap(lora, "b.safetensors", 40)
    assert only(lora) == ["clean.safetensors", "stray.safetensors"]


def test_the_generation_of_the_output_is_read_back(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "a.safetensors", blocks=40)
    _, dest = remap(lora, "b.safetensors", 52)
    assert identified(dest).generation.blocks == 52
