"""Groups and statistics of block maps: units are folders, quantiles are interpolated."""

import dataclasses
import random
from pathlib import Path

import numpy as np
import pytest

from anima_merger.core.blockmap import BlockMapError, CellKey, LoraBlockMap
from anima_merger.core.blockmap.groups import (
    UNLABELED,
    GroupsReport,
    GroupStats,
    group_maps,
    group_typed,
    quantile,
)
from anima_merger.core.blockmap.labels import LabelRow, LoraLabels

MLP0 = CellKey.main(0, "mlp")
MLP1 = CellKey.main(1, "mlp")
ATTN0 = CellKey.main(0, "self_attn")
ADALN0 = CellKey.main(0, "adaln")
EXTRA = CellKey.of_group("final_layer")


def mk(
    path: str,
    energies: dict[CellKey, float],
    *,
    fmt: str = "kohya",
    rank_max: int = 8,
    te: int = 0,
    dit_rank_max: int | None = None,
) -> LoraBlockMap:
    return LoraBlockMap.from_energies(
        Path(path),
        fmt,  # type: ignore[arg-type]
        28,
        {key: (1, energy) for key, energy in energies.items()},
        text_encoder_modules=te,
        text_encoder_energy=1.0 if te else 0.0,
        rank_min=1,
        rank_max=rank_max,
        dit_rank_max=dit_rank_max,
    )


def labels_of(*rows: tuple[str, str]) -> LoraLabels:
    return LoraLabels(
        rows=tuple(LabelRow(path=Path(p), type=t) for p, t in rows),
        sha256="0" * 64,
        source=Path("/l.csv"),
    )


def group(report: GroupsReport, kind: str, name: str) -> GroupStats:
    found = [g for g in report.groups if (g.kind, g.name) == (kind, name)]
    assert len(found) == 1, [(g.kind, g.name) for g in report.groups]
    return found[0]


def test_quantiles_use_linear_interpolation_like_numpy() -> None:
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.25) == pytest.approx(1.75)
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert quantile([1.0, 2.0, 3.0, 4.0], 0.75) == pytest.approx(3.25)
    assert quantile([1.0, 2.0, 3.0, 4.0, 5.0], 0.25) == 2.0
    assert quantile([5.0], 0.75) == 5.0
    assert quantile([3.0, 1.0, 2.0], 0.5) == 2.0  # the input order does not matter
    assert quantile([1.0, 9.0], 0.0) == 1.0 and quantile([1.0, 9.0], 1.0) == 9.0


def test_quantiles_agree_with_numpy_on_random_data() -> None:
    rng = random.Random(7)
    for size in (2, 3, 10, 51):
        values = [rng.random() for _ in range(size)]
        for q in (0.25, 0.5, 0.75):
            assert quantile(values, q) == pytest.approx(float(np.quantile(values, q)), abs=1e-12)


def test_quantile_refuses_empty_input_and_bad_q() -> None:
    with pytest.raises(BlockMapError, match="quantile"):
        quantile([], 0.5)
    with pytest.raises(BlockMapError, match="quantile"):
        quantile([1.0], 1.5)


def test_epoch_files_of_a_folder_are_averaged_into_one_unit() -> None:
    maps = [
        mk("/r/run1/e1.safetensors", {MLP0: 1.0}),
        mk("/r/run1/e2.safetensors", {MLP1: 1.0}),
        mk("/r/run2/e1.safetensors", {MLP0: 1.0}),
    ]
    report = group_maps(maps, labels_of(("/r", "style")))
    style = group(report, "type", "style")
    assert style.n == 2 and style.files == 3
    assert style.cells[MLP0].n == 2
    assert style.cells[MLP0].mean == pytest.approx((0.5 + 1.0) / 2)
    assert style.cells[MLP1].mean == pytest.approx((0.5 + 0.0) / 2)
    assert style.cells[MLP0].median == pytest.approx(0.75)
    assert style.cells[MLP0].p25 == pytest.approx(0.625)
    assert style.cells[MLP0].p75 == pytest.approx(0.875)


def test_many_epochs_in_one_folder_do_not_weigh_more_than_a_single_file_folder() -> None:
    maps = [mk(f"/r/big/e{i}.safetensors", {MLP0: 1.0}) for i in range(10)]
    maps.append(mk("/r/small/e1.safetensors", {MLP1: 1.0}))
    stats = group(group_maps(maps, None), "type", UNLABELED)
    assert stats.cells[MLP0].mean == pytest.approx(0.5)
    assert stats.cells[MLP1].mean == pytest.approx(0.5)


def test_a_folder_with_two_types_counts_as_two_units() -> None:
    maps = [
        (mk("/r/mixed/a.safetensors", {MLP0: 1.0}), "style"),
        (mk("/r/mixed/b.safetensors", {MLP1: 1.0}), "character"),
    ]
    report = group_typed(maps)
    assert group(report, "type", "style").n == 1
    assert group(report, "type", "character").n == 1
    assert group(report, "type", "style").cells[MLP0].mean == 1.0
    # in an automatic group both types of the folder are two separate units
    assert group(report, "rank", "8").n == 2


def test_files_without_a_label_are_unlabeled() -> None:
    maps = [mk("/r/a/x.safetensors", {MLP0: 1.0}), mk("/other/y.safetensors", {MLP0: 1.0})]
    report = group_maps(maps, labels_of(("/r", "concept")))
    assert group(report, "type", "concept").n == 1
    assert group(report, "type", UNLABELED).n == 1


def test_null_maps_are_excluded_and_listed() -> None:
    maps = [mk("/r/a/x.safetensors", {MLP0: 1.0}), mk("/r/b/z.safetensors", {MLP0: 0.0})]
    report = group_maps(maps, None)
    assert report.null_maps == (Path("/r/b/z.safetensors"),)
    assert group(report, "type", UNLABELED).n == 1
    assert report.units == 1


def test_only_null_maps_give_no_groups() -> None:
    report = group_maps([mk("/r/b/z.safetensors", {MLP0: 0.0})], None)
    assert report.groups == () and report.null_maps == (Path("/r/b/z.safetensors"),)
    assert group_maps([], None).groups == ()


def test_automatic_groups_by_format_components_and_rank() -> None:
    maps = [
        mk("/r/a/x.safetensors", {MLP0: 1.0}, fmt="kohya", rank_max=16),
        mk("/r/b/x.safetensors", {MLP0: 1.0, ADALN0: 1.0}, fmt="peft", rank_max=8),
        mk("/r/c/x.safetensors", {MLP0: 1.0, EXTRA: 1.0}, fmt="kohya", rank_max=8, te=3),
        mk("/r/d/x.safetensors", {MLP0: 1.0}, fmt="kohya", rank_max=16),
    ]
    report = group_maps(maps, None)
    kinds = [(g.kind, g.name, g.n) for g in report.groups]
    assert kinds == [
        ("type", UNLABELED, 4),
        ("format", "kohya", 2),
        ("format", "kohya+extra+te", 1),
        ("format", "peft+adaln", 1),
        ("rank", "8", 2),
        ("rank", "16", 2),
    ]


def test_types_come_in_a_fixed_order_and_the_result_ignores_the_input_order() -> None:
    maps = [
        mk("/r/a/x.safetensors", {MLP0: 1.0}),
        mk("/r/b/x.safetensors", {MLP1: 1.0}),
        mk("/r/c/x.safetensors", {MLP0: 1.0, MLP1: 1.0}),
        mk("/q/d/x.safetensors", {ATTN0: 1.0}),
    ]
    labels = labels_of(("/r/a", "other"), ("/r/b", "character"), ("/r/c", "style"))
    forward = group_maps(maps, labels)
    backward = group_maps(list(reversed(maps)), labels)
    assert [g.name for g in forward.groups if g.kind == "type"] == [
        "character",
        "style",
        "other",
        UNLABELED,
    ]
    assert forward == backward


def test_cells_are_in_layout_order_and_extra_groups_are_sorted() -> None:
    maps = [
        mk("/r/a/x.safetensors", {MLP0: 1.0, EXTRA: 1.0}),
        mk("/r/b/x.safetensors", {MLP0: 1.0, CellKey.of_group("adapter"): 1.0}),
    ]
    cells = list(group(group_maps(maps, None), "type", UNLABELED).cells)
    assert cells[:4] == [CellKey.main(0, c) for c in ("self_attn", "cross_attn", "mlp", "adaln")]
    assert cells[-2:] == [CellKey.of_group("adapter"), EXTRA]
    assert len(cells) == 28 * 4 + 2


def test_a_cell_a_unit_does_not_have_counts_as_zero() -> None:
    maps = [
        mk("/r/a/x.safetensors", {MLP0: 1.0, ADALN0: 1.0}),
        mk("/r/b/x.safetensors", {MLP0: 1.0}),
    ]
    stats = group(group_maps(maps, None), "type", UNLABELED)
    assert stats.cells[ADALN0].n == 2
    assert stats.cells[ADALN0].mean == pytest.approx(0.25)
    assert stats.cells[ADALN0].median == pytest.approx(0.25)


def test_block_component_and_extra_views() -> None:
    maps = [
        mk("/r/a/x.safetensors", {MLP0: 1.0, ATTN0: 1.0, MLP1: 2.0}),
        mk("/r/b/x.safetensors", {MLP0: 1.0, EXTRA: 1.0}),
    ]
    stats = group(group_maps(maps, None), "type", UNLABELED)
    assert len(stats.blocks) == 28 and stats.blocks[2].mean == 0.0
    # unit a: block0 = 0.5, block1 = 0.5; unit b: block0 = 0.5, extra = 0.5
    assert stats.blocks[0].mean == pytest.approx(0.5)
    assert stats.blocks[1].mean == pytest.approx(0.25)
    assert list(stats.components) == ["self_attn", "cross_attn", "mlp", "adaln"]
    assert stats.components["mlp"].mean == pytest.approx((0.75 + 0.5) / 2)
    assert stats.extra.mean == pytest.approx(0.25)
    assert stats.extra.median == pytest.approx(0.25)
    assert stats.extra.p75 == pytest.approx(0.375)
    assert stats.blocks[0].n == 2


def test_the_results_are_immutable() -> None:
    report = group_maps([mk("/r/a/x.safetensors", {MLP0: 1.0})], None)
    with pytest.raises(dataclasses.FrozenInstanceError):
        report.units = 5  # type: ignore[misc]
    with pytest.raises(TypeError):
        report.groups[0].cells[MLP0] = report.groups[0].cells[MLP1]  # type: ignore[index]


def test_the_rank_group_is_the_largest_rank_of_the_dit_not_of_the_whole_file() -> None:
    # DiT rank 16, text encoder rank 64: the file's largest rank is 64, the group is 16
    maps = [
        mk("/r/a/x.safetensors", {MLP0: 1.0}, rank_max=64, dit_rank_max=16, te=3),
        mk("/r/b/x.safetensors", {MLP0: 1.0}, rank_max=16, dit_rank_max=16),
    ]
    report = group_maps(maps, None)
    ranks = [(g.name, g.n) for g in report.groups if g.kind == "rank"]
    assert ranks == [("16", 2)]


def test_without_a_dit_rank_the_rank_group_falls_back_to_the_file_rank() -> None:
    report = group_maps([mk("/r/a/x.safetensors", {MLP0: 1.0}, rank_max=8)], None)
    assert [g.name for g in report.groups if g.kind == "rank"] == ["8"]
