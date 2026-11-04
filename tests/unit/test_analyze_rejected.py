"""A file the structure check rejects still explains itself; others are refused outright."""

from pathlib import Path

import pytest

from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_types import MAX_LISTED
from anima_merger.core.arch import LoraNotCheckpoint, NotAnimaModel
from anima_merger.core.io import ScaledFp8File, read_header
from tests.st_files import write_safetensors
from tests.synthetic import checkpoint_layout, write_lora
from tests.unit.analyze_helpers import write_model

BLOCK3 = "blocks.3.mlp.layer1.weight"


def test_a_missing_tensor_is_reported_with_what_the_file_is_and_no_weights_are_read(
    tmp_path: Path,
) -> None:
    path = write_model(tmp_path / "m.safetensors", drop={BLOCK3})
    result = analyze_checkpoint(read_header(path), read_weights=True)
    assert result.rejection is not None
    assert result.rejection.error_type == "IncompleteModel"
    assert "missing" in result.rejection.message
    assert (result.generation, result.block_count, result.prefix) == ("anima-2b", 28, "net.")
    assert result.missing_keys.total == 1 and result.missing_keys.shown == ("net." + BLOCK3,)
    assert result.extra_keys.total == 0
    assert result.scan is None
    assert result.tensor_count == len(checkpoint_layout(28)) - 1
    assert result.file_name == "m.safetensors" and result.size_bytes == path.stat().st_size


def test_extra_tensors_are_listed_and_the_list_is_bounded_with_the_exact_total(
    tmp_path: Path,
) -> None:
    extra = {f"junk.{n}": (1,) for n in range(200)}
    path = write_model(tmp_path / "m.safetensors", add=extra)
    result = analyze_checkpoint(read_header(path), read_weights=False)
    assert result.rejection is not None
    assert result.extra_keys.total == 200
    assert len(result.extra_keys.shown) == MAX_LISTED
    assert result.extra_keys.omitted == 200 - MAX_LISTED
    assert result.missing_keys.total == 0


def test_a_block_count_with_no_generation_has_no_profile_to_compare_with(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors", add={"blocks.28.mlp.layer1.weight": (4, 4)})
    result = analyze_checkpoint(read_header(path), read_weights=False)
    assert result.rejection is not None
    assert result.rejection.error_type == "UnsupportedGeneration"
    assert result.block_count == 29 and result.generation is None
    assert result.missing_keys.total == 0 and result.extra_keys.total == 0
    assert result.tensor_count > 0 and result.dtypes


def test_a_lora_and_a_foreign_file_are_refused_with_their_own_errors(tmp_path: Path) -> None:
    lora = write_lora(tmp_path / "lora.safetensors", blocks=28)
    with pytest.raises(LoraNotCheckpoint):
        analyze_checkpoint(read_header(lora), read_weights=False)
    other = write_safetensors(tmp_path / "other.safetensors", {"w": ("F32", (2,))})
    with pytest.raises(NotAnimaModel):
        analyze_checkpoint(read_header(other), read_weights=False)


def test_a_scaled_fp8_file_is_refused_even_without_reading_weights(tmp_path: Path) -> None:
    path = write_model(
        tmp_path / "m.safetensors", add={"blocks.0.self_attn.q_proj.scale_weight": (1,)}
    )
    with pytest.raises(ScaledFp8File):
        analyze_checkpoint(read_header(path), read_weights=False)


def test_key_diff_of_a_file_without_the_anima_marker_finds_nothing(tmp_path: Path) -> None:
    from anima_merger.core.analyze_structure import key_diff

    other = write_safetensors(tmp_path / "other.safetensors", {"w": ("F32", (2,))})
    diff = key_diff(read_header(other))
    assert (diff.prefix, diff.block_count, diff.generation) == (None, None, None)
    assert diff.missing.total == 0 and diff.extra.total == 0


def test_a_block_key_with_a_number_that_is_not_one_does_not_count_as_a_block(
    tmp_path: Path,
) -> None:
    path = write_model(tmp_path / "m.safetensors", add={"blocks.x.w": (1,)})
    result = analyze_checkpoint(read_header(path), read_weights=False)
    assert result.block_count == 28 and result.extra_keys.shown == ("net.blocks.x.w",)
