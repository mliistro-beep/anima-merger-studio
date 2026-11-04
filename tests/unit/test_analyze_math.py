"""The chunked float64 sums against a float64 reference, with a chunk that does not divide the
data (so the last chunk is short and many chunks are added)."""

import math
from pathlib import Path

import pytest
import torch

from anima_merger.core import analyze_math
from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_compare import compare_checkpoints
from anima_merger.core.io import read_header
from tests.synthetic import write_checkpoint


@pytest.fixture
def small_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analyze_math, "CHUNK", 7)


def random_pair(count: int = 1003) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1234)
    shape = (count // 17 + 1, 17)
    return torch.randn(shape, generator=generator), torch.randn(shape, generator=generator)


def test_sum_squares_matches_a_float64_reference_with_many_short_chunks(
    small_chunks: None,
) -> None:
    values, _ = random_pair()
    reference = float((values.double() ** 2).sum())
    assert analyze_math.sum_squares(values) == pytest.approx(reference, rel=1e-13)


def test_pair_sums_match_a_float64_reference_with_many_short_chunks(small_chunks: None) -> None:
    a, b = random_pair()
    got = analyze_math.pair_sums(a, b)
    ad, bd = a.double(), b.double()
    assert got.a_squares == pytest.approx(float((ad * ad).sum()), rel=1e-13)
    assert got.b_squares == pytest.approx(float((bd * bd).sum()), rel=1e-13)
    assert got.dot == pytest.approx(float((ad * bd).sum()), rel=1e-12)
    assert got.delta_squares == pytest.approx(float(((ad - bd) ** 2).sum()), rel=1e-13)


def test_a_chunk_larger_than_the_data_and_an_empty_tensor_give_the_same_results() -> None:
    a, b = random_pair(50)
    whole = analyze_math.pair_sums(a, b)
    assert whole.a_squares == pytest.approx(float((a.double() ** 2).sum()))
    assert analyze_math.sum_squares(torch.empty(0)) == 0.0
    assert analyze_math.norm(4.0) == math.sqrt(4.0)


def test_analysis_and_comparison_do_not_depend_on_the_chunk_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = write_checkpoint(
        tmp_path / "a.safetensors", blocks=28, seed=1, values="random", dtype="F32"
    )
    b = write_checkpoint(
        tmp_path / "b.safetensors", blocks=28, seed=2, values="random", dtype="F32"
    )
    headers = (read_header(a), read_header(b))
    scan = analyze_checkpoint(headers[0]).scan
    comparison = compare_checkpoints(*headers)
    monkeypatch.setattr(analyze_math, "CHUNK", 7)
    small_scan = analyze_checkpoint(headers[0]).scan
    small = compare_checkpoints(*headers)
    assert scan is not None and small_scan is not None
    for big_row, small_row in zip(scan.norms, small_scan.norms, strict=True):
        assert small_row.l2_norm == pytest.approx(big_row.l2_norm, rel=1e-12)
    assert comparison.main_blocks is not None and small.main_blocks is not None
    assert small.main_blocks.delta_norm == pytest.approx(
        comparison.main_blocks.delta_norm, rel=1e-12
    )
    assert small.main_blocks.cosine == pytest.approx(comparison.main_blocks.cosine or 0, rel=1e-12)
