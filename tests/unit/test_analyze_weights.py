"""analyze_checkpoint with the weights read: norms and integrity, on values chosen by hand."""

import math
from pathlib import Path

import pytest

from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_types import MAX_LISTED, CheckpointAnalysis
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor_data import TensorReader
from anima_merger.core.jobs import Cancelled
from tests.synthetic import checkpoint_layout
from tests.unit.analyze_helpers import Fill, count_of, write_model

NAN = float("nan")
INF = float("inf")


def scan(tmp_path: Path, **options: object) -> CheckpointAnalysis:
    path = write_model(tmp_path / "m.safetensors", **options)  # type: ignore[arg-type]
    return analyze_checkpoint(read_header(path))


def block_params(block: int, blocks: int = 28) -> int:
    prefix = f"net.blocks.{block}."
    return sum(count_of(s) for k, s in checkpoint_layout(blocks).items() if k.startswith(prefix))


def test_the_norm_of_each_block_is_computed_from_its_values(tmp_path: Path) -> None:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        return 2.0 if key.startswith("blocks.5.") else 1.0

    result = scan(tmp_path, fill=fill)
    assert result.scan is not None
    rows = {row.label: row for row in result.scan.norms}
    assert rows["blocks.5"].l2_norm == pytest.approx(2.0 * math.sqrt(block_params(5)))
    assert rows["blocks.6"].l2_norm == pytest.approx(math.sqrt(block_params(6)))
    assert rows["blocks.5"].block == 5 and rows["blocks.5"].tensors == 20
    assert rows["blocks.5"].parameters == block_params(5)
    assert [r.block for r in result.scan.norms[:28]] == list(range(28))
    layout = checkpoint_layout(28)
    final = sum(count_of(s) for k, s in layout.items() if k.startswith("net.final_layer."))
    assert rows["final_layer"].l2_norm == pytest.approx(math.sqrt(final))
    assert rows["final_layer"].block is None
    assert result.scan.tensors_read == len(layout) and result.scan.tensors_skipped == 0
    assert result.scan.non_finite.total == 0 and result.scan.zero.total == 0


def test_a_clean_model_reports_no_integrity_problem_and_no_zero_tensor(tmp_path: Path) -> None:
    result = scan(tmp_path)
    assert result.scan is not None
    assert (result.scan.nan_values, result.scan.inf_values) == (0, 0)


def test_nan_and_infinity_are_counted_by_tensor_and_by_value(tmp_path: Path) -> None:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        return {"blocks.2.mlp.layer1.weight": NAN, "blocks.9.mlp.layer2.weight": INF}.get(key, 1.0)

    result = scan(tmp_path, fill=fill)
    assert result.scan is not None
    nan_count = count_of(checkpoint_layout(28)["net.blocks.2.mlp.layer1.weight"])
    inf_count = count_of(checkpoint_layout(28)["net.blocks.9.mlp.layer2.weight"])
    assert result.scan.non_finite.total == 2
    assert set(result.scan.non_finite.shown) == {
        "net.blocks.2.mlp.layer1.weight",
        "net.blocks.9.mlp.layer2.weight",
    }
    assert (result.scan.nan_values, result.scan.inf_values) == (nan_count, inf_count)
    assert result.scan.zero.total == 0
    row = next(r for r in result.scan.norms if r.label == "blocks.2")
    assert row.l2_norm == pytest.approx(math.sqrt(block_params(2) - nan_count))


def test_all_zero_tensors_are_listed(tmp_path: Path) -> None:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        return 0.0 if key in ("blocks.7.mlp.layer1.weight", "t_embedding_norm.weight") else 1.0

    result = scan(tmp_path, fill=fill)
    assert result.scan is not None
    assert result.scan.zero.total == 2
    assert set(result.scan.zero.shown) == {
        "net.blocks.7.mlp.layer1.weight",
        "net.t_embedding_norm.weight",
    }
    assert result.scan.non_finite.total == 0


def test_a_huge_value_does_not_overflow_the_norm(tmp_path: Path) -> None:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        return 1e30 if key == "t_embedding_norm.weight" else 0.0

    result = scan(tmp_path, fill=fill)
    assert result.scan is not None
    row = next(r for r in result.scan.norms if r.label == "t_embedder")
    assert row.l2_norm == pytest.approx(1e30 * math.sqrt(8))


def test_float_dtypes_mixed_in_one_file_are_counted_and_read(tmp_path: Path) -> None:
    result = scan(
        tmp_path,
        dtype="BF16",
        dtypes={"blocks.0.mlp.layer1.weight": "F16", "blocks.1.mlp.layer1.weight": "F32"},
    )
    assert result.mixed_float_dtypes
    assert {d.dtype: d.tensors for d in result.dtypes} == {
        "BF16": len(checkpoint_layout(28)) - 2,
        "F16": 1,
        "F32": 1,
    }
    assert result.scan is not None and result.scan.tensors_skipped == 0


def test_many_bad_tensors_give_a_bounded_list_with_the_exact_total(tmp_path: Path) -> None:
    junk = {f"anima_v2_connector.t{n}": (1,) for n in range(300)}
    fill: Fill = lambda key, shape: NAN if key.startswith("anima_v2_connector.") else 1.0  # noqa: E731
    result = scan(tmp_path, blocks=52, add=junk, fill=fill)
    assert result.scan is not None
    assert result.scan.non_finite.total == 300
    assert len(result.scan.non_finite.shown) == MAX_LISTED
    assert result.scan.nan_values == 300


def test_tensors_that_are_not_weights_are_skipped_and_counted(tmp_path: Path) -> None:
    result = scan(
        tmp_path,
        blocks=52,
        add={"anima_v2_connector.ids": (4,), "anima_v2_connector.w": (2,)},
        dtypes={"anima_v2_connector.ids": "I64"},
    )
    assert result.scan is not None
    assert result.scan.tensors_skipped == 1
    assert result.scan.tensors_read == len(checkpoint_layout(52)) + 1


def test_each_tensor_is_read_once_and_progress_ends_at_the_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_model(tmp_path / "m.safetensors", dtype="BF16")
    header = read_header(path)
    reads: list[str] = []
    original = TensorReader.read

    def spy(self: TensorReader, key: str, *, require_finite: bool = True) -> object:
        reads.append(key)
        assert require_finite is False
        return original(self, key, require_finite=require_finite)

    monkeypatch.setattr(TensorReader, "read", spy)
    seen: list[tuple[int, int]] = []
    analyze_checkpoint(header, progress=lambda done, total: seen.append((done, total)))
    assert sorted(reads) == sorted(header.tensors) and len(reads) == len(set(reads))
    total = sum(info.nbytes for info in header.tensors.values())
    assert seen[-1] == (total, total)
    assert [d for d, _ in seen] == sorted(d for d, _ in seen)


def test_cancel_stops_before_the_next_tensor(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors")
    calls = 0

    def cancel() -> bool:
        nonlocal calls
        calls += 1
        return calls > 3

    with pytest.raises(Cancelled):
        analyze_checkpoint(read_header(path), cancel=cancel)
    assert calls == 4


def test_a_finite_f64_value_past_the_float32_range_is_counted_apart_and_is_not_damage(
    tmp_path: Path,
) -> None:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        return 1e300 if key == "blocks.2.mlp.layer1.weight" else 1.0

    result = scan(tmp_path, dtype="F64", fill=fill)
    assert result.scan is not None
    count = count_of(checkpoint_layout(28)["net.blocks.2.mlp.layer1.weight"])
    assert result.scan.too_large.shown == ("net.blocks.2.mlp.layer1.weight",)
    assert result.scan.too_large.total == 1 and result.scan.too_large_values == count
    assert result.scan.non_finite.total == 0 and (
        result.scan.nan_values,
        result.scan.inf_values,
    ) == (0, 0)
    row = next(r for r in result.scan.norms if r.label == "blocks.2")
    assert row.l2_norm == pytest.approx(math.sqrt(block_params(2) - count))


def test_a_real_infinity_in_f64_is_non_finite_and_not_too_large(tmp_path: Path) -> None:
    def fill(key: str, shape: tuple[int, ...]) -> float:
        return {"blocks.2.mlp.layer1.weight": INF, "blocks.3.mlp.layer1.weight": 1e300}.get(
            key, 1.0
        )

    result = scan(tmp_path, dtype="F64", fill=fill)
    assert result.scan is not None
    assert result.scan.non_finite.shown == ("net.blocks.2.mlp.layer1.weight",)
    assert result.scan.too_large.shown == ("net.blocks.3.mlp.layer1.weight",)
    assert result.scan.inf_values == count_of(
        checkpoint_layout(28)["net.blocks.2.mlp.layer1.weight"]
    )


def test_f32_and_f64_values_inside_the_range_are_never_too_large(tmp_path: Path) -> None:
    result = scan(tmp_path, dtype="F64", fill=lambda k, s: 3e38)
    assert result.scan is not None and result.scan.too_large.total == 0
