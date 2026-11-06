"""The in-memory remap marker of a LoraSource and how the index checks it."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.arch import AnimaModel, manifest_between
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_delta_errors import LoraGenerationMismatch
from anima_merger.core.lora_delta_index import build_delta_index
from anima_merger.core.lora_delta_source import LoraSource, MemoryRemap
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.weights import BlockWeights
from tests.unit.lora_delta_helpers import checkpoint, lora, source


def _remapped(
    tmp_path: Path, target: int, lora_blocks: int = 28, source_blocks: int | None = None
) -> tuple[SafetensorsHeader, AnimaModel, LoraSource]:
    header, model = checkpoint(tmp_path, target)
    lh, _ = lora(tmp_path, model, lora_blocks=lora_blocks)
    verdict = identify_lora(lh)
    assert isinstance(verdict, IdentifiedLora)
    item = LoraSource.remapped(
        lh,
        verdict.parsed,
        1.0,
        BlockWeights(model.profile),
        model.profile,
        source_blocks=source_blocks,
    )
    return header, model, item


@pytest.mark.parametrize("target", [40, 52])
def test_the_index_accepts_a_source_remapped_in_memory(tmp_path: Path, target: int) -> None:
    header, model, item = _remapped(tmp_path, target)
    assert (item.source_blocks, item.mapped_blocks) == (28, target)
    assert item.remap is not None
    assert item.remap == MemoryRemap(item.remap.original, 28, target)
    index = build_delta_index(header, model, [item])
    manifest = manifest_between(28, target)
    for module in item.parsed.modules:
        assert module.target.block in {manifest.new_position(b) for b in range(28)}
    assert len(index.by_key) == len(item.parsed.modules) == 280


def test_the_remapped_modules_keep_the_factors_of_the_file(tmp_path: Path) -> None:
    _, _, item = _remapped(tmp_path, 40)
    assert item.remap is not None
    original = {m.down_key: m for m in item.remap.original.modules}
    assert {m.down_key for m in item.parsed.modules} == set(original)
    assert all(m.rank == original[m.down_key].rank for m in item.parsed.modules)


def test_a_smaller_source_without_the_marker_is_still_refused(tmp_path: Path) -> None:
    header, model = checkpoint(tmp_path, 40)
    lh, parsed = lora(tmp_path, model, lora_blocks=28)
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [source(lh, parsed, model)])


def test_a_marker_with_modules_that_were_not_remapped_is_refused(tmp_path: Path) -> None:
    header, model, item = _remapped(tmp_path, 40)
    _, plain = lora(tmp_path, model, lora_blocks=28)
    forged = replace(item, parsed=plain)  # the blocks were never moved
    with pytest.raises(LoraGenerationMismatch) as error:
        build_delta_index(header, model, [forged])
    assert "remap" in str(error.value)


def test_a_marker_for_another_target_is_refused(tmp_path: Path) -> None:
    header, model, item = _remapped(tmp_path, 40)
    assert item.remap is not None
    forged = replace(item, remap=replace(item.remap, to_blocks=52))
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [forged])


def test_a_marker_that_does_not_go_up_is_refused(tmp_path: Path) -> None:
    header, model, item = _remapped(tmp_path, 40)
    assert item.remap is not None
    forged = replace(item, remap=replace(item.remap, from_blocks=40))
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [forged])


def test_a_marker_whose_origin_differs_from_the_stated_one_is_refused(tmp_path: Path) -> None:
    header, model, item = _remapped(tmp_path, 52)
    assert item.remap is not None
    other = _remapped(tmp_path, 52, source_blocks=40)[2]
    forged = replace(item, origin=other.origin)
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [forged])


def test_a_source_of_the_larger_generation_cannot_be_remapped(tmp_path: Path) -> None:
    _, model = checkpoint(tmp_path, 28)
    lh, _ = lora(tmp_path, model)
    verdict = identify_lora(lh)
    assert isinstance(verdict, IdentifiedLora)
    with pytest.raises(LoraGenerationMismatch):
        LoraSource.remapped(lh, verdict.parsed, 1.0, BlockWeights(model.profile), model.profile)


def test_the_marker_does_not_bypass_the_weights_check(tmp_path: Path) -> None:
    from anima_merger.core.weights_errors import BlockCountMismatch

    header, model, item = _remapped(tmp_path, 40)
    _, other = checkpoint(tmp_path, 28)
    swapped = replace(item, weights=BlockWeights(other.profile))
    with pytest.raises(BlockCountMismatch):
        build_delta_index(header, model, [swapped])


def test_the_marker_is_not_tied_to_the_strength(tmp_path: Path) -> None:
    header, model, item = _remapped(tmp_path, 40)
    index = build_delta_index(header, model, [replace(item, strength=-2.0)])
    assert {c.weight for cs in index.by_key.values() for c in cs} == {-2.0}


def test_an_original_replaced_by_another_parsed_lora_of_the_same_path_is_refused(
    tmp_path: Path,
) -> None:
    header, model, item = _remapped(tmp_path, 40)
    assert item.remap is not None
    original = item.remap.original
    other = replace(original, modules=original.modules[:-1])  # same path, one module fewer
    forged = replace(item, remap=replace(item.remap, original=other))
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [forged])


def test_a_marker_from_a_generation_to_the_same_one_is_refused(tmp_path: Path) -> None:
    header, model, item = _remapped(tmp_path, 40)
    assert item.remap is not None
    forged = replace(
        item,
        origin=replace(item.origin, blocks=40),
        remap=replace(item.remap, from_blocks=40),
    )
    with pytest.raises(LoraGenerationMismatch):
        build_delta_index(header, model, [forged])


def test_a_smaller_source_whose_marker_was_removed_is_refused(tmp_path: Path) -> None:
    header, model, item = _remapped(tmp_path, 40)
    with pytest.raises(LoraGenerationMismatch) as error:
        build_delta_index(header, model, [replace(item, remap=None)])
    assert "anima-merger remap" in str(error.value)
