"""compare_checkpoints on tiny models with constant values, so every number is computed by hand."""

import math
from pathlib import Path

import pytest

from anima_merger.core.analyze_compare import compare_checkpoints
from anima_merger.core.arch import PREFIXES, LoraNotCheckpoint
from anima_merger.core.io import ScaledFp8File, read_header
from anima_merger.core.io_tensor_data import TensorReader, TensorReadError
from anima_merger.core.jobs import Cancelled
from tests.synthetic import checkpoint_layout, write_lora
from tests.unit.analyze_helpers import write_model
from tests.unit.compare_helpers import make, params, stats_of

LAYER1 = "blocks.5.mlp.layer1.weight"


def test_identical_files_have_distance_zero_cosine_one_and_every_tensor_identical(
    tmp_path: Path,
) -> None:
    result = make(tmp_path, a_options={"dtype": "BF16"}, b_options={"dtype": "BF16"})
    assert not result.swapped
    for stats in (stats_of(result.main_blocks), stats_of(result.extras)):
        assert stats.delta_norm == 0.0 and stats.relative == 0.0
        assert stats.cosine == pytest.approx(1.0)
        assert stats.identical == stats.tensors
    assert stats_of(result.main_blocks).tensors == 28 * 20
    assert result.unmatched == ()
    assert [(b.block, b.source_block) for b in result.blocks] == [(n, n) for n in range(28)]
    assert (result.name_a, result.name_b) == ("a.safetensors", "b.safetensors")
    assert (result.generation_a, result.blocks_a) == ("anima-2b", 28)


def test_one_changed_block_is_found_with_its_hand_computed_distance(tmp_path: Path) -> None:
    result = make(tmp_path, b=lambda key, shape: 1.5 if key == LAYER1 else 1.0)
    n1 = params(LAYER1)
    block = params("blocks.5.")
    changed = [b for b in result.blocks if stats_of(b.stats).delta_norm > 0]
    assert [b.block for b in changed] == [5]
    stats = stats_of(changed[0].stats)
    assert stats.delta_norm == pytest.approx(math.sqrt(0.25 * n1))
    assert stats.a_norm == pytest.approx(math.sqrt(block))
    assert stats.relative == pytest.approx(math.sqrt(0.25 * n1 / block))
    assert stats.cosine == pytest.approx(
        (block + 0.5 * n1) / math.sqrt(block * (block + 1.25 * n1))
    )
    assert stats.identical == 19 and stats.tensors == 20
    assert stats_of(result.main_blocks).identical == 28 * 20 - 1
    assert stats_of(result.extras).delta_norm == 0.0


def test_a_change_in_one_component_is_attributed_to_it(tmp_path: Path) -> None:
    def b(key: str, shape: tuple[int, ...]) -> float:
        return 3.0 if key.startswith("blocks.3.adaln_modulation_mlp.1") else 1.0

    result = make(tmp_path, b=b)
    block3 = next(x for x in result.blocks if x.block == 3)
    by_component = {c.component: stats_of(c.stats) for c in block3.components}
    assert list(by_component) == ["self_attn", "cross_attn", "mlp", "adaln"]
    assert by_component["adaln"].delta_norm == pytest.approx(
        2.0 * math.sqrt(params("blocks.3.adaln_modulation_mlp.1"))
    )
    assert all(by_component[c].delta_norm == 0.0 for c in ("self_attn", "cross_attn", "mlp"))
    totals = {c.component: stats_of(c.stats) for c in result.components}
    assert totals["adaln"].delta_norm == by_component["adaln"].delta_norm
    assert totals["mlp"].delta_norm == 0.0


def test_a_change_outside_the_blocks_does_not_move_the_main_blocks(tmp_path: Path) -> None:
    result = make(tmp_path, b=lambda key, shape: 2.0 if key.startswith("llm_adapter.") else 1.0)
    assert stats_of(result.main_blocks).delta_norm == 0.0
    assert stats_of(result.main_blocks).relative == 0.0
    group = {g.group: stats_of(g.stats) for g in result.groups}
    assert group["llm_adapter"].relative == pytest.approx(1.0)
    assert group["final_layer"].relative == 0.0
    extras = params("") - params("blocks.")
    assert stats_of(result.extras).relative == pytest.approx(
        math.sqrt(params("llm_adapter.") / extras)
    )
    assert stats_of(result.extras).relative != stats_of(result.main_blocks).relative


def test_forty_blocks_against_twenty_eight_meet_by_the_manifest(tmp_path: Path) -> None:
    # the new block 3 of the 40-block model is the old block 2; block 2 is an insertion
    def b(key: str, shape: tuple[int, ...]) -> float:
        return 3.0 if key.startswith("blocks.2.") else 1.0

    result = make(tmp_path, b=b, a_options={"blocks": 40}, b_options={"blocks": 28})
    rows = {r.block: r for r in result.blocks}
    assert rows[3].source_block == 2
    assert stats_of(rows[3].stats).relative == pytest.approx(2.0)
    assert rows[2].source_block is None and rows[2].stats is None
    inserted = {2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36}  # DOCS/anima-format.md manifest
    assert {n for n, r in rows.items() if r.stats is None} == inserted
    assert all(
        stats_of(r.stats).delta_norm == 0.0 for n, r in rows.items() if n not in inserted | {3}
    )
    listed = {(u.group, u.reason): u for u in result.unmatched if u.side == "A"}
    assert listed[("blocks.2", "inserted_block")].tensors == 20
    assert listed[("pos_embedder", "copied_not_compared")].tensors == 3
    assert (result.blocks_a, result.blocks_b) == (40, 28)


def test_the_smaller_model_given_first_is_swapped_and_the_result_is_the_same(
    tmp_path: Path,
) -> None:
    small = write_model(tmp_path / "small.safetensors", blocks=28)
    big = write_model(tmp_path / "big.safetensors", blocks=40, fill=lambda k, s: 2.0)
    forward = compare_checkpoints(read_header(big), read_header(small))
    reverse = compare_checkpoints(read_header(small), read_header(big))
    assert not forward.swapped and reverse.swapped
    assert reverse.name_a == "big.safetensors" and reverse.name_b == "small.safetensors"
    assert (reverse.blocks_a, reverse.blocks_b) == (40, 28)
    assert reverse.main_blocks == forward.main_blocks and reverse.blocks == forward.blocks


def test_a_tensor_of_a_with_norm_zero_has_no_relative_distance_or_cosine(tmp_path: Path) -> None:
    result = make(
        tmp_path,
        a=lambda key, shape: 0.0 if key.startswith("blocks.4.") else 1.0,
        b=lambda key, shape: 0.0 if key.startswith("blocks.6.") else 1.0,
    )
    rows = {r.block: stats_of(r.stats) for r in result.blocks}
    assert rows[4].a_norm == 0.0 and rows[4].relative is None and rows[4].cosine is None
    assert rows[4].delta_norm == pytest.approx(math.sqrt(params("blocks.4.")))
    assert rows[6].b_norm == 0.0 and rows[6].cosine is None
    assert rows[6].relative == pytest.approx(1.0)


def test_two_zero_blocks_are_identical_with_no_cosine(tmp_path: Path) -> None:
    zero = lambda key, shape: 0.0 if key.startswith("blocks.4.") else 1.0  # noqa: E731
    result = make(tmp_path, a=zero, b=zero)
    row = stats_of(next(r for r in result.blocks if r.block == 4).stats)
    assert (row.delta_norm, row.relative, row.cosine, row.identical) == (0.0, None, None, 20)


def test_f16_against_bf16_is_compared_by_value_and_is_not_byte_identical(tmp_path: Path) -> None:
    result = make(
        tmp_path,
        a=lambda k, s: 0.5,
        b=lambda k, s: 0.5,
        a_options={"dtype": "F16"},
        b_options={"dtype": "BF16"},
    )
    stats = stats_of(result.main_blocks)
    assert stats.delta_norm == 0.0 and stats.cosine == pytest.approx(1.0)
    assert stats.identical == 0


def test_different_prefixes_are_compared_as_the_same_names(tmp_path: Path) -> None:
    result = make(tmp_path, b_options={"prefix": PREFIXES[1]})
    assert stats_of(result.main_blocks).identical == 28 * 20
    assert result.unmatched == ()


def test_huge_values_do_not_overflow(tmp_path: Path) -> None:
    result = make(
        tmp_path,
        a=lambda k, s: 1e30 if k == LAYER1 else 0.0,
        b=lambda k, s: 2e30 if k == LAYER1 else 0.0,
    )
    stats = stats_of(next(r for r in result.blocks if r.block == 5).stats)
    n1 = params(LAYER1)
    assert stats.delta_norm == pytest.approx(1e30 * math.sqrt(n1), rel=1e-6)
    assert stats.relative == pytest.approx(1.0)
    assert stats.cosine == pytest.approx(1.0)


def test_tensors_of_other_shapes_and_unreadable_dtypes_are_listed_not_hidden(
    tmp_path: Path,
) -> None:
    from dataclasses import replace

    from tests.synthetic import TINY_DIMS

    result = make(
        tmp_path,
        b_options={"dims": replace(TINY_DIMS, hidden=16), "dtypes": {LAYER1: "I64"}},
    )
    reasons = {(u.side, u.group, u.reason) for u in result.unmatched}
    assert ("A", "blocks.0", "shape_differs") in reasons
    total_a = len(checkpoint_layout(28))
    compared = stats_of(result.main_blocks).tensors + stats_of(result.extras).tensors
    left = sum(u.tensors for u in result.unmatched if u.side == "A")
    assert compared + left == total_a


def test_an_integer_tensor_in_a_matched_place_is_listed(tmp_path: Path) -> None:
    result = make(tmp_path, b_options={"dtypes": {LAYER1: "I64"}})
    row = next(u for u in result.unmatched if u.reason == "dtype_not_read")
    assert (row.side, row.group, row.tensors) == ("A", "blocks.5", 1)


def test_tensors_only_b_has_are_listed_on_the_b_side(tmp_path: Path) -> None:
    result = make(tmp_path, a_options={"blocks": 40}, b_options={"blocks": 40})
    sides = {(u.side, u.group, u.reason) for u in result.unmatched}
    assert ("B", "pos_embedder", "not_used") in sides
    assert ("A", "pos_embedder", "copied_not_compared") in sides


def test_each_tensor_is_read_once_and_progress_ends_at_the_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = write_model(tmp_path / "a.safetensors")
    b = write_model(tmp_path / "b.safetensors")
    reads: list[str] = []
    original = TensorReader.read

    def spy(self: TensorReader, key: str, *, require_finite: bool = True) -> object:
        reads.append(key)
        return original(self, key, require_finite=require_finite)

    monkeypatch.setattr(TensorReader, "read", spy)
    seen: list[tuple[int, int]] = []
    compare_checkpoints(read_header(a), read_header(b), progress=lambda d, t: seen.append((d, t)))
    header = read_header(a)
    assert len(reads) == 2 * len(header.tensors)
    total = 2 * sum(info.nbytes for info in header.tensors.values())
    assert seen[-1] == (total, total)


def test_cancel_stops_before_the_next_pair(tmp_path: Path) -> None:
    a = write_model(tmp_path / "a.safetensors")
    b = write_model(tmp_path / "b.safetensors")
    calls = 0

    def cancel() -> bool:
        nonlocal calls
        calls += 1
        return calls > 2

    with pytest.raises(Cancelled):
        compare_checkpoints(read_header(a), read_header(b), cancel=cancel)
    assert calls == 3


def test_a_nan_in_a_tensor_stops_the_comparison_with_a_clear_error(tmp_path: Path) -> None:
    a = write_model(
        tmp_path / "a.safetensors", fill=lambda k, s: float("nan") if k == LAYER1 else 1.0
    )
    b = write_model(tmp_path / "b.safetensors")
    with pytest.raises(TensorReadError, match="NaN"):
        compare_checkpoints(read_header(a), read_header(b))


def test_a_lora_and_a_scaled_fp8_file_are_refused(tmp_path: Path) -> None:
    good = write_model(tmp_path / "good.safetensors")
    lora = write_lora(tmp_path / "lora.safetensors", blocks=28)
    scaled = write_model(
        tmp_path / "scaled.safetensors", add={"blocks.0.self_attn.q_proj.scale_weight": (1,)}
    )
    with pytest.raises(LoraNotCheckpoint):
        compare_checkpoints(read_header(lora), read_header(good))
    with pytest.raises(ScaledFp8File):
        compare_checkpoints(read_header(good), read_header(scaled))


def test_f64_values_that_differ_below_float32_resolution_are_not_identical(
    tmp_path: Path,
) -> None:
    result = make(
        tmp_path,
        a=lambda k, s: 1.0,
        b=lambda k, s: 1.0 + 1e-12 if k == LAYER1 else 1.0,
        a_options={"dtype": "F64"},
        b_options={"dtype": "F64"},
    )
    stats = stats_of(result.main_blocks)
    assert stats.delta_norm == 0.0  # the distances are computed in float32
    assert stats.identical == stats.tensors - 1


def test_equal_f64_tensors_are_identical(tmp_path: Path) -> None:
    result = make(tmp_path, a_options={"dtype": "F64"}, b_options={"dtype": "F64"})
    assert stats_of(result.main_blocks).identical == 28 * 20
    assert stats_of(result.extras).identical == stats_of(result.extras).tensors


def test_identical_is_about_the_stored_bits_so_minus_zero_and_zero_differ(tmp_path: Path) -> None:
    result = make(
        tmp_path,
        a=lambda k, s: 0.0 if k == LAYER1 else 1.0,
        b=lambda k, s: -0.0 if k == LAYER1 else 1.0,
    )
    stats = stats_of(result.main_blocks)
    assert stats.delta_norm == 0.0 and stats.identical == stats.tensors - 1


def test_f64_against_f32_is_never_identical(tmp_path: Path) -> None:
    result = make(tmp_path, a_options={"dtype": "F64"}, b_options={"dtype": "F32"})
    assert stats_of(result.main_blocks).identical == 0


def test_a_block_whose_pairs_were_all_skipped_still_shows_the_block_of_b_it_meets(
    tmp_path: Path,
) -> None:
    keys = {k[len("net.") :]: "I64" for k in checkpoint_layout(28) if k.startswith("net.blocks.5.")}
    result = make(tmp_path, b_options={"dtypes": keys})
    row = next(r for r in result.blocks if r.block == 5)
    assert row.stats is None and row.source_block == 5
    assert next(r for r in result.blocks if r.block == 6).source_block == 6


def test_the_source_of_a_skipped_block_comes_from_the_key_map_across_generations(
    tmp_path: Path,
) -> None:
    keys = {k[len("net.") :]: "I64" for k in checkpoint_layout(28) if k.startswith("net.blocks.2.")}
    result = make(tmp_path, a_options={"blocks": 40}, b_options={"blocks": 28, "dtypes": keys})
    rows = {r.block: r for r in result.blocks}
    assert rows[3].stats is None and rows[3].source_block == 2  # skipped, but it meets B's block 2
    assert rows[2].source_block is None  # an inserted block meets nothing
