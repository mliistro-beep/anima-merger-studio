"""Heat maps built from the results of analyze, compare and compat, without recomputing them."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_compare_types import BlockDistance, Comparison
from anima_merger.core.analyze_types import CheckpointAnalysis, NormRow, Rejection
from anima_merger.core.io import read_header
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_types import CellRow, LoraAnalysis
from anima_merger.heatmap import (
    InvalidHeatmapData,
    Mode,
    NothingToMap,
    ScaleKind,
    heatmap_from_checkpoint,
    heatmap_from_comparison,
    heatmap_from_lora,
    heatmaps_from_pair,
)
from anima_merger.heatmap.build_lora import shares_by_part
from anima_merger.heatmap.levels import single_level
from tests.unit.analyze_helpers import write_model
from tests.unit.cli_analyze_lora_helpers import make_lora
from tests.unit.compare_helpers import make, stats_of
from tests.unit.compat_cli_helpers import lora_pair_partial
from tests.unit.compat_helpers import only_pair, run_paths

BLOCK_FILL_KEY = "blocks."


def _checkpoint(tmp_path: Path, blocks: int = 28) -> CheckpointAnalysis:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        return float(int(key.split(".")[1]) + 1) if key.startswith(BLOCK_FILL_KEY) else 1.0

    path = write_model(tmp_path / "m.safetensors", blocks=blocks, fill=fill)
    return analyze_checkpoint(read_header(path), read_weights=True)


def _lora(tmp_path: Path) -> LoraAnalysis:
    return analyze_lora(read_header(make_lora(tmp_path)), read_weights=True)


# --- checkpoint ---------------------------------------------------------------------------


@pytest.mark.parametrize("blocks", [28, 40])
def test_a_checkpoint_map_has_one_value_per_block_and_the_norms_of_the_analysis(
    tmp_path: Path, blocks: int
) -> None:
    analysis = _checkpoint(tmp_path, blocks)
    heatmap = heatmap_from_checkpoint(analysis)
    assert heatmap.blocks == blocks and heatmap.mode is Mode.SINGLE
    assert [row.part for row in heatmap.rows] == ["all"]
    assert analysis.scan is not None
    expected = {row.block: row.l2_norm for row in analysis.scan.norms if row.block is not None}
    assert heatmap.rows[0].values == tuple(expected[n] for n in range(blocks))
    assert heatmap.reliability == "certo"
    assert heatmap.reading is not None and heatmap.reading.reliability == "da verificare su Anima"
    assert heatmap.levels()[0][-1] == 7


def test_the_checkpoint_map_uses_the_numbers_it_is_given_and_does_not_measure_again(
    tmp_path: Path,
) -> None:
    analysis = _checkpoint(tmp_path)
    assert analysis.scan is not None
    norms = tuple(
        replace(row, l2_norm=2.5 if row.block == 3 else 1.0) if row.block is not None else row
        for row in analysis.scan.norms
    )
    forged = replace(analysis, scan=replace(analysis.scan, norms=norms))
    values = heatmap_from_checkpoint(forged).rows[0].values
    assert values[3] == 2.5 and values[4] == 1.0


def test_a_block_without_a_norm_is_missing(tmp_path: Path) -> None:
    analysis = _checkpoint(tmp_path)
    assert analysis.scan is not None
    norms = tuple(row for row in analysis.scan.norms if row.block != 7)
    heatmap = heatmap_from_checkpoint(replace(analysis, scan=replace(analysis.scan, norms=norms)))
    assert heatmap.rows[0].values[7] is None
    assert heatmap.missing_blocks() == (7,)


def test_a_norm_that_is_not_finite_is_marked_missing_and_the_map_says_so(tmp_path: Path) -> None:
    analysis = _checkpoint(tmp_path)
    assert analysis.scan is not None
    norms = tuple(
        replace(row, l2_norm=math.nan) if row.block == 2 else row for row in analysis.scan.norms
    )
    heatmap = heatmap_from_checkpoint(replace(analysis, scan=replace(analysis.scan, norms=norms)))
    assert heatmap.rows[0].values[2] is None
    assert any("not a finite number" in note and "1 value" in note for note in heatmap.notes)


def test_a_checkpoint_whose_weights_were_not_read_has_nothing_to_map(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors")
    analysis = analyze_checkpoint(read_header(path), read_weights=False)
    with pytest.raises(NothingToMap, match="--header-only"):
        heatmap_from_checkpoint(analysis)


def test_a_rejected_checkpoint_has_nothing_to_map(tmp_path: Path) -> None:
    analysis = replace(
        _checkpoint(tmp_path), scan=None, block_count=None, rejection=Rejection("X", "bad")
    )
    with pytest.raises(NothingToMap, match="rejected|could not be read"):
        heatmap_from_checkpoint(analysis)


def test_a_scan_with_no_block_norm_has_nothing_to_map(tmp_path: Path) -> None:
    analysis = _checkpoint(tmp_path)
    assert analysis.scan is not None
    other = NormRow("final_layer", None, 1, 1, 1.0)
    forged = replace(analysis, scan=replace(analysis.scan, norms=(other,)))
    with pytest.raises(NothingToMap, match="no block"):
        heatmap_from_checkpoint(forged)


def test_a_norm_past_the_last_block_is_refused(tmp_path: Path) -> None:
    analysis = _checkpoint(tmp_path)
    assert analysis.scan is not None
    extra = NormRow("blocks.99", 99, 1, 1, 1.0)
    forged = replace(analysis, scan=replace(analysis.scan, norms=(*analysis.scan.norms, extra)))
    with pytest.raises(InvalidHeatmapData, match="block 99"):
        heatmap_from_checkpoint(forged)


def test_the_checkpoint_norms_are_an_open_scale(tmp_path: Path) -> None:
    heatmap = heatmap_from_checkpoint(_checkpoint(tmp_path))
    assert heatmap.legend().scale is ScaleKind.OPEN


def test_two_norms_for_the_same_block_are_refused_not_overwritten(tmp_path: Path) -> None:
    analysis = _checkpoint(tmp_path)
    assert analysis.scan is not None
    twice = NormRow("blocks.3 again", 3, 1, 1, 9.0)
    forged = replace(analysis, scan=replace(analysis.scan, norms=(*analysis.scan.norms, twice)))
    with pytest.raises(InvalidHeatmapData, match="block 3.*twice"):
        heatmap_from_checkpoint(forged)


# --- LoRA ---------------------------------------------------------------------------------


def test_a_lora_map_has_a_total_row_and_one_row_per_component_that_exists(
    tmp_path: Path,
) -> None:
    analysis = _lora(tmp_path)
    heatmap = heatmap_from_lora(analysis)
    assert analysis.weights is not None
    assert heatmap.blocks == analysis.weights.block_count
    present = {cell.component for cell in analysis.weights.cells if cell.component}
    parts = [row.part for row in heatmap.rows]
    assert parts[0] == "all"
    assert set(parts[1:]) == present
    assert parts[1:] == [c for c in ("self_attn", "cross_attn", "mlp", "adaln") if c in present]
    assert heatmap.reliability == "certo"


def test_the_lora_values_are_the_shares_of_the_cells_in_percent(tmp_path: Path) -> None:
    analysis = _lora(tmp_path)
    heatmap = heatmap_from_lora(analysis)
    assert analysis.weights is not None
    for row in heatmap.rows[1:]:
        for block, value in enumerate(row.values):
            cells = [
                c for c in analysis.weights.cells if c.block == block and c.component == row.part
            ]
            expected = 100.0 * math.fsum(c.share for c in cells) if cells else None
            assert value == pytest.approx(expected)
    total = heatmap.rows[0].values
    parts_sum = [
        math.fsum(row.values[b] or 0.0 for row in heatmap.rows[1:]) for b in range(heatmap.blocks)
    ]
    assert list(total) == pytest.approx(parts_sum)


def test_a_block_with_no_module_is_missing_in_the_lora_map(tmp_path: Path) -> None:
    analysis = _lora(tmp_path)
    assert analysis.weights is not None
    cells = tuple(c for c in analysis.weights.cells if c.block != 4)
    heatmap = heatmap_from_lora(replace(analysis, weights=replace(analysis.weights, cells=cells)))
    assert all(row.values[4] is None for row in heatmap.rows)
    assert 4 in heatmap.missing_blocks()


def test_a_lora_cell_past_the_last_block_is_refused(tmp_path: Path) -> None:
    analysis = _lora(tmp_path)
    assert analysis.weights is not None
    cell = CellRow(99, "mlp", None, 1, 1.0, 1.0, 0.1)
    forged = replace(analysis.weights, cells=(*analysis.weights.cells, cell))
    with pytest.raises(InvalidHeatmapData, match="block 99"):
        heatmap_from_lora(replace(analysis, weights=forged))


def test_a_lora_whose_weights_were_not_read_has_nothing_to_map(tmp_path: Path) -> None:
    analysis = analyze_lora(read_header(make_lora(tmp_path)), read_weights=False)
    with pytest.raises(NothingToMap, match="--header-only"):
        heatmap_from_lora(analysis)


def test_a_lora_variant_has_nothing_to_map_and_the_message_says_why(tmp_path: Path) -> None:
    analysis = replace(
        analyze_lora(read_header(make_lora(tmp_path)), read_weights=False),
        variants=("LoHa",),
        weights_note="LoHa weights are not measured.",
    )
    with pytest.raises(NothingToMap, match="LoHa weights are not measured"):
        heatmap_from_lora(analysis)


def test_a_lora_with_only_cells_outside_the_blocks_has_nothing_to_map(tmp_path: Path) -> None:
    analysis = _lora(tmp_path)
    assert analysis.weights is not None
    outside = tuple(
        replace(c, block=None, component=None, target_group="x_embedder")
        for c in analysis.weights.cells
    )
    forged = replace(analysis.weights, cells=outside)
    with pytest.raises(NothingToMap, match="no block"):
        heatmap_from_lora(replace(analysis, weights=forged))


def test_a_lora_share_that_is_not_finite_is_marked_missing(tmp_path: Path) -> None:
    analysis = _lora(tmp_path)
    assert analysis.weights is not None
    first = analysis.weights.cells[0]
    assert first.block is not None
    cells = (replace(first, share=math.inf), *analysis.weights.cells[1:])
    heatmap = heatmap_from_lora(replace(analysis, weights=replace(analysis.weights, cells=cells)))
    assert heatmap.notes and "not a finite number" in heatmap.notes[0]
    assert all(v is None or math.isfinite(v) for row in heatmap.rows for v in row.values)


def test_the_lora_shares_are_an_open_scale_because_they_split_a_hundred_over_the_blocks(
    tmp_path: Path,
) -> None:
    assert heatmap_from_lora(_lora(tmp_path)).legend().scale is ScaleKind.OPEN


def test_the_grouping_gives_one_sum_per_block_and_part_and_one_per_block() -> None:
    cells = tuple(
        CellRow(block, part, None, 1, 1.0, 1.0, share)
        for block, part, share in (
            (0, "mlp", 0.1),
            (0, "mlp", 0.2),
            (0, "self_attn", 0.3),
            (2, "mlp", 0.4),
            (1, None, 0.05),
            (None, None, 0.9),
        )
    )
    values, skipped = shares_by_part(cells, 3, ("mlp", "self_attn"))
    assert skipped == 0
    assert values[None] == pytest.approx((60.0, 5.0, 40.0))
    assert values["mlp"] == pytest.approx((30.0, None, 40.0))
    assert values["self_attn"] == pytest.approx((30.0, None, None))


def test_the_grouping_leaves_out_a_sum_that_is_not_finite_and_counts_it() -> None:
    cells = (
        CellRow(0, "mlp", None, 1, 1.0, 1.0, math.inf),
        CellRow(1, "mlp", None, 1, 1.0, 1.0, 0.5),
    )
    values, skipped = shares_by_part(cells, 2, ("mlp",))
    assert values["mlp"] == (None, 50.0) and values[None] == (None, 50.0)
    assert skipped == 2


# --- compare ------------------------------------------------------------------------------


def _comparison(tmp_path: Path) -> Comparison:
    return make(tmp_path, b=lambda k, s: 1.5 if k == "blocks.5.mlp.layer1.weight" else 1.0)


def test_a_comparison_map_shows_the_relative_distance_in_percent_per_block_and_part(
    tmp_path: Path,
) -> None:
    comparison = _comparison(tmp_path)
    heatmap = heatmap_from_comparison(comparison)
    assert heatmap.mode is Mode.SINGLE and heatmap.blocks == comparison.blocks_a
    assert heatmap.rows[0].part == "all"
    assert "mlp" in [row.part for row in heatmap.rows]
    block5 = comparison.blocks[5]
    assert heatmap.rows[0].values[5] == pytest.approx(100.0 * stats_of(block5.stats).relative)  # type: ignore[operator]
    assert heatmap.rows[0].values[4] == 0.0
    assert (heatmap.levels()[0][5] or 0) > 0 and heatmap.levels()[0][4] == 0
    assert max(level for row in heatmap.levels() for level in row if level is not None) == 7
    mlp = next(row for row in heatmap.rows if row.part == "mlp")
    assert mlp.values[5] is not None and mlp.values[5] > 0.0
    assert heatmap.reliability == "certo"


def test_identical_models_give_an_all_zero_map(tmp_path: Path) -> None:
    heatmap = heatmap_from_comparison(make(tmp_path))
    assert heatmap.legend().all_zero


def test_the_distance_is_an_open_scale_because_it_can_go_past_a_hundred_percent(
    tmp_path: Path,
) -> None:
    assert heatmap_from_comparison(_comparison(tmp_path)).legend().scale is ScaleKind.OPEN


def test_two_distances_for_the_same_block_are_refused(tmp_path: Path) -> None:
    comparison = _comparison(tmp_path)
    blocks = (*comparison.blocks, comparison.blocks[2])
    with pytest.raises(InvalidHeatmapData, match="block 2.*twice"):
        heatmap_from_comparison(replace(comparison, blocks=blocks))


def test_two_values_of_the_same_component_in_a_block_are_refused(tmp_path: Path) -> None:
    comparison = _comparison(tmp_path)
    block = next(b for b in comparison.blocks if b.components)
    doubled = replace(block, components=(*block.components, block.components[0]))
    blocks = tuple(doubled if b is block else b for b in comparison.blocks)
    with pytest.raises(InvalidHeatmapData, match="twice"):
        heatmap_from_comparison(replace(comparison, blocks=blocks))


def test_a_block_that_could_not_be_compared_is_missing(tmp_path: Path) -> None:
    comparison = _comparison(tmp_path)
    blocks = (
        BlockDistance(comparison.blocks[0].block, None, None, ()),
        *comparison.blocks[1:],
    )
    heatmap = heatmap_from_comparison(replace(comparison, blocks=blocks))
    assert heatmap.rows[0].values[0] is None


def test_a_distance_with_an_undefined_relative_value_is_missing(tmp_path: Path) -> None:
    comparison = _comparison(tmp_path)
    first = comparison.blocks[0]
    undefined = replace(stats_of(first.stats), relative=None)
    blocks = (replace(first, stats=undefined), *comparison.blocks[1:])
    heatmap = heatmap_from_comparison(replace(comparison, blocks=blocks))
    assert heatmap.rows[0].values[0] is None


def test_swapped_files_are_noted_on_the_map(tmp_path: Path) -> None:
    heatmap = heatmap_from_comparison(replace(_comparison(tmp_path), swapped=True))
    assert any("swapped" in note for note in heatmap.notes)


def test_a_comparison_with_nothing_compared_has_nothing_to_map(tmp_path: Path) -> None:
    comparison = _comparison(tmp_path)
    blocks = tuple(BlockDistance(b.block, None, None, ()) for b in comparison.blocks)
    with pytest.raises(NothingToMap, match="nothing"):
        heatmap_from_comparison(replace(comparison, blocks=blocks))


def test_a_comparison_block_past_the_last_one_is_refused(tmp_path: Path) -> None:
    comparison = _comparison(tmp_path)
    blocks = (*comparison.blocks, replace(comparison.blocks[0], block=99))
    with pytest.raises(InvalidHeatmapData, match="block 99"):
        heatmap_from_comparison(replace(comparison, blocks=blocks))


# --- compat -------------------------------------------------------------------------------


def test_a_pair_gives_a_comparison_map_of_shares_and_a_single_map_of_overlap(
    tmp_path: Path,
) -> None:
    report = run_paths(*lora_pair_partial(tmp_path))
    pair = only_pair(report)
    shares, overlap = heatmaps_from_pair(pair, blocks=report.target_blocks)
    assert shares.mode is Mode.COMPARISON and overlap.mode is Mode.SINGLE
    assert shares.blocks == overlap.blocks == report.target_blocks
    assert shares.label_a == "LoRA 1" and shares.label_b == "LoRA 2"
    for row in pair.blocks:
        assert shares.rows[0].values[row.block] == pytest.approx(
            100.0 * (row.share_a - row.share_b)
        )
        expected = row.measures.overlap_adjusted if row.significant else None
        assert overlap.rows[0].values[row.block] == (
            None if expected is None else pytest.approx(expected)
        )
    assert shares.reliability == overlap.reliability == "certo"
    assert overlap.reading is not None and overlap.reading.reliability == "da verificare su Anima"
    assert any("small share" in note for note in overlap.notes)


def test_the_overlap_has_a_fixed_scale_from_0_to_1_and_the_share_difference_is_symmetric(
    tmp_path: Path,
) -> None:
    report = run_paths(*lora_pair_partial(tmp_path))
    shares, overlap = heatmaps_from_pair(only_pair(report), blocks=report.target_blocks)
    assert overlap.legend().scale is ScaleKind.FIXED
    assert (overlap.legend().minimum, overlap.legend().maximum) == (0.0, 1.0)
    assert shares.legend().scale is ScaleKind.OPEN
    for value, level in zip(overlap.rows[0].values, overlap.levels()[0], strict=True):
        assert level == (None if value is None else single_level(value, 1.0))


def test_two_rows_of_the_pair_for_the_same_block_are_refused(tmp_path: Path) -> None:
    report = run_paths(*lora_pair_partial(tmp_path))
    pair = only_pair(report)
    twice = replace(pair, blocks=(*pair.blocks, pair.blocks[0]))
    with pytest.raises(InvalidHeatmapData, match="twice"):
        heatmaps_from_pair(twice, blocks=report.target_blocks)


def test_the_collision_blocks_have_the_higher_overlap(tmp_path: Path) -> None:
    report = run_paths(*lora_pair_partial(tmp_path))
    _, overlap = heatmaps_from_pair(only_pair(report), blocks=report.target_blocks)
    values = overlap.rows[0].values
    inside = [v for n in range(14, 19) if (v := values[n]) is not None]
    outside = [v for n, v in enumerate(values) if v is not None and not 14 <= n <= 18]
    assert inside and outside and min(inside) > max(outside)


def test_a_pair_block_past_the_last_one_is_refused(tmp_path: Path) -> None:
    report = run_paths(*lora_pair_partial(tmp_path))
    with pytest.raises(InvalidHeatmapData, match="block"):
        heatmaps_from_pair(only_pair(report), blocks=10)
