"""The index from checkpoint weight keys to the LoRA modules that change them."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.lora_delta_errors import (
    InvalidDeltaValue,
    InvalidLoraFactors,
    LoraFileMismatch,
    LoraGenerationMismatch,
    LoraTargetMismatch,
)
from anima_merger.core.lora_delta_index import build_delta_index
from anima_merger.core.lora_format import parse_lora
from anima_merger.core.remap_errors import InvalidSourceGeneration
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_errors import BlockCountMismatch
from tests.synthetic import TINY_DIMS, write_checkpoint
from tests.unit.lora_delta_helpers import CopyingWeights, checkpoint, lora, source
from tests.unit.remap_helpers import remap


@pytest.mark.parametrize("blocks", [28, 40, 52])
@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize("prefix", ["net.", "model.diffusion_model."])
def test_every_module_maps_to_its_checkpoint_key(
    tmp_path: Path, blocks: int, fmt: str, prefix: str
) -> None:
    header, model = checkpoint(tmp_path, blocks, prefix)
    lora_header, parsed = lora(tmp_path, model, fmt=fmt, modules="with_adaln")  # type: ignore[arg-type]
    index = build_delta_index(header, model, [source(lora_header, parsed, model)])
    expected = {model.file_key(m.target.weight_key) for m in parsed.modules}
    assert set(index.by_key) == expected
    assert len(parsed.modules) == blocks * 16  # 10 attention and mlp linears + 6 adaLN
    for module in parsed.modules:
        (contribution,) = index.by_key[model.file_key(module.target.weight_key)]
        assert contribution.module is module
        assert contribution.source_index == 0
        assert contribution.weight == 1.0
        assert model.file_key(module.target.weight_key).startswith(prefix)
    assert index.text_encoder_left_out == ()


def test_each_contribution_has_the_strength_and_weights_of_its_lora(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    ha, pa = lora(tmp_path, model, name="a", seed=1)
    hb, pb = lora(tmp_path, model, name="b", seed=2)
    weights = BlockWeights(model.profile).with_block(0, 0.5)
    index = build_delta_index(
        header, model, [source(ha, pa, model, 0.5), source(hb, pb, model, -1.0, weights)]
    )
    key = model.file_key("blocks.0.mlp.layer1.weight")
    first, second = index.by_key[key]
    assert (first.source_index, first.weight) == (0, 0.5)
    assert (second.source_index, second.weight) == (1, -0.5)
    other = index.by_key[model.file_key("blocks.1.mlp.layer1.weight")]
    assert [c.weight for c in other] == [0.5, -1.0]
    assert index.sources[1].parsed is pb


def test_a_tensor_the_weights_copy_gets_no_weight(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    lh, parsed = lora(tmp_path, model)
    key = parsed.modules[0].target.weight_key

    weights = CopyingWeights(model.profile)
    index = build_delta_index(header, model, [source(lh, parsed, model, 1.0, weights)])
    assert all(c.weight is None for cs in index.by_key.values() for c in cs)
    assert key


def test_text_encoder_modules_are_left_out_and_reported(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    lh, parsed = lora(tmp_path, model, text_encoder=True)
    assert parsed.text_encoder_modules
    index = build_delta_index(header, model, [source(lh, parsed, model)])
    (left_out,) = index.text_encoder_left_out
    assert left_out.source_index == 0
    assert left_out.path == parsed.path
    assert left_out.module_count == len(parsed.text_encoder_modules)
    assert all(c.module.target.part != "text_encoder" for cs in index.by_key.values() for c in cs)


def test_a_lora_of_another_checkpoint_shape_names_the_key(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    other = read_header(
        write_checkpoint(tmp_path / "other.safetensors", blocks=28, dims=_dims(hidden=16))
    )
    other_model = detect_anima(other)
    lh, parsed = lora(tmp_path, other_model, dims=_dims(hidden=16))
    with pytest.raises(LoraTargetMismatch) as error:
        build_delta_index(header, model, [source(lh, parsed, model)])
    text = str(error.value)
    assert "blocks." in text
    assert "(" in text and "weight" in text


def _dims(**changes: int):  # type: ignore[no-untyped-def]
    return replace(TINY_DIMS, **changes)


def test_a_larger_lora_on_a_smaller_checkpoint_is_refused(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path, 28)
    _, model40 = checkpoint(tmp_path, 40)
    lh, parsed = lora(tmp_path, model40)
    with pytest.raises(LoraGenerationMismatch) as error:
        build_delta_index(header, model, [source(lh, parsed, model40)])
    text = str(error.value)
    assert "40 blocks" in text
    assert "28" in text


def test_a_lora_parsed_against_another_profile_than_the_checkpoint_is_refused(
    tmp_path: Path,
) -> None:
    header, model = checkpoint(tmp_path, 28)
    _, model40 = checkpoint(tmp_path, 40)
    lh, parsed = lora(tmp_path, model40)
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [source(lh, parsed, model40)])


@pytest.mark.parametrize("blocks", [40, 52])
def test_a_28_block_lora_on_a_larger_checkpoint_is_refused_with_the_remap_advice(
    tmp_path: Path, blocks: int
) -> None:
    header, model = checkpoint(tmp_path, blocks)
    lh, parsed = lora(tmp_path, model, lora_blocks=28)
    with pytest.raises(LoraGenerationMismatch) as error:
        build_delta_index(header, model, [source(lh, parsed, model)])
    text = str(error.value)
    assert "made for 28 blocks" in text
    assert f"the model has {blocks}" in text
    assert "anima-merger remap" in text
    assert f"--blocks {blocks}" in text
    assert str(lh.path) in text


def test_a_lora_remapped_by_the_app_is_accepted_on_the_larger_checkpoint(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path, 40)
    _, small = checkpoint(tmp_path, 28)
    original, _ = lora(tmp_path, small, name="small")
    _, remapped_path = remap(original.path, "remapped.safetensors", 40)
    remapped_header = read_header(remapped_path)
    parsed = parse_lora(remapped_header, model.profile)
    item = source(remapped_header, parsed, model)
    assert item.source_blocks == 40
    index = build_delta_index(header, model, [item])
    assert len(index.by_key) == len(parsed.modules)


def test_an_explicit_source_generation_overrides_the_guess(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path, 40)
    lh, parsed = lora(tmp_path, model, lora_blocks=28)
    guessed = source(lh, parsed, model)
    assert (guessed.source_blocks, guessed.origin.assumed) == (28, True)
    given = source(lh, parsed, model, source_blocks=40)
    assert (given.source_blocks, given.origin.assumed) == (40, False)
    assert len(build_delta_index(header, model, [given]).by_key) == len(parsed.modules)


def test_an_explicit_source_generation_below_the_blocks_of_the_lora_is_refused(
    tmp_path: Path,
) -> None:
    _, model = checkpoint(tmp_path, 40)
    lh, parsed = lora(tmp_path, model)
    with pytest.raises(InvalidSourceGeneration):
        source(lh, parsed, model, source_blocks=28)


def test_an_explicit_generation_wins_over_the_stamp_and_can_make_it_refused(
    tmp_path: Path,
) -> None:
    header, model = checkpoint(tmp_path, 40)
    _, small = checkpoint(tmp_path, 28)
    original, _ = lora(tmp_path, small, name="small")
    _, remapped_path = remap(original.path, "remapped.safetensors", 40)
    remapped_header = read_header(remapped_path)
    parsed = parse_lora(remapped_header, model.profile)
    forced = source(remapped_header, parsed, model, source_blocks=52)
    assert forced.source_blocks == 52
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [forced])


def test_weights_for_another_block_count_are_refused(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path, 28)
    _, model40 = checkpoint(tmp_path, 40)
    lh, parsed = lora(tmp_path, model)
    with pytest.raises(BlockCountMismatch):
        build_delta_index(
            header, model, [source(lh, parsed, model, 1.0, BlockWeights(model40.profile))]
        )


def test_a_header_that_is_not_the_one_of_the_lora_is_refused(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    ha, pa = lora(tmp_path, model, name="a")
    hb, _ = lora(tmp_path, model, name="b")
    with pytest.raises(LoraFileMismatch, match="header"):
        source(hb, pa, model)


def test_a_model_that_is_not_the_checkpoint_of_the_header_is_refused(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    other_header, _ = checkpoint(tmp_path, 40)
    lh, parsed = lora(tmp_path, model)
    with pytest.raises(LoraFileMismatch, match="checkpoint"):
        build_delta_index(other_header, model, [source(lh, parsed, model)])


def test_a_key_missing_from_the_checkpoint_is_named(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    lh, parsed = lora(tmp_path, model)
    key = model.file_key(parsed.modules[0].target.weight_key)
    from types import MappingProxyType

    smaller = MappingProxyType({k: v for k, v in header.tensors.items() if k != key})
    with pytest.raises(LoraTargetMismatch, match="blocks.0"):
        build_delta_index(replace(header, tensors=smaller), model, [source(lh, parsed, model)])


def test_no_source_gives_an_empty_index(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    index = build_delta_index(header, model, [])
    assert dict(index.by_key) == {}
    assert index.sources == ()


def test_the_index_is_read_only(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    lh, parsed = lora(tmp_path, model)
    index = build_delta_index(header, model, [source(lh, parsed, model)])
    with pytest.raises(TypeError):
        index.by_key["x"] = ()  # type: ignore[index]
    with pytest.raises(AttributeError):
        index.sources = ()  # type: ignore[misc]


def test_a_module_whose_rank_disagrees_with_its_tensors_is_refused(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path)
    lh, parsed = lora(tmp_path, model, rank=4)
    forged = replace(parsed, modules=(replace(parsed.modules[0], rank=3), *parsed.modules[1:]))
    with pytest.raises(InvalidLoraFactors, match="rank 3"):
        build_delta_index(header, model, [source(lh, forged, model)])


def test_a_strength_that_is_not_finite_is_refused(tmp_path: Path) -> None:
    _, model = checkpoint(tmp_path)
    lh, parsed = lora(tmp_path, model)
    with pytest.raises(InvalidDeltaValue, match="strength"):
        source(lh, parsed, model, strength=float("nan"))
