"""A merge whose weights give back one of its models unchanged is a warning (M4.10f1 fix).

With weighted_sum and slerp a weight of 1 everywhere gives B and 0 everywhere gives A; with
add_difference 0 everywhere gives A. The page can reach these by mistake (the flat preset with
its default upper value of 1), so the check says it before any file is written.
"""

from pathlib import Path

import pytest

from anima_merger.core.merge_ckpt import check_merge
from anima_merger.core.safety import Code, Level
from tests.unit.merge_helpers import ckpt, request_for, weights_for
from tests.unit.safety_helpers import codes


@pytest.fixture
def models(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("abc")]


@pytest.mark.parametrize("method", ["weighted_sum", "slerp"])
def test_every_weight_one_says_the_result_is_b(models: list[Path], method: str) -> None:
    report = check_merge(request_for(models[:2], method, glob=1.0))

    (finding,) = [f for f in report.findings if f.code is Code.MERGE_GIVES_B]
    assert finding.level is Level.WARNING
    assert "B unchanged" in finding.message


@pytest.mark.parametrize(
    ("method", "count"),
    [
        ("weighted_sum", 2),
        ("slerp", 2),
        ("add_difference", 3),
        ("cosine_a", 2),
        ("cosine_b", 2),
        ("model_stock", 3),
    ],
)
def test_every_weight_zero_says_the_result_is_a(
    models: list[Path], method: str, count: int
) -> None:
    report = check_merge(request_for(models[:count], method, glob=0.0))

    assert Code.MERGE_GIVES_A in codes(report.findings)
    assert Code.MERGE_GIVES_B not in codes(report.findings)


def test_add_difference_at_one_is_a_real_merge(models: list[Path]) -> None:
    report = check_merge(request_for(models, "add_difference", glob=1.0))

    assert not {Code.MERGE_GIVES_A, Code.MERGE_GIVES_B} & set(codes(report.findings))


def test_one_block_with_another_weight_is_a_real_merge(models: list[Path]) -> None:
    weights = weights_for(models[0], 1.0).with_block(5, 0.5)

    report = check_merge(request_for(models[:2], weights=weights))

    assert Code.MERGE_GIVES_B not in codes(report.findings)


def test_a_weight_between_is_a_real_merge(models: list[Path]) -> None:
    report = check_merge(request_for(models[:2], glob=0.5))

    assert report.findings == ()


@pytest.mark.parametrize("method", ["cosine_a", "cosine_b"])
def test_the_automatic_methods_at_one_are_their_full_result(
    models: list[Path], method: str
) -> None:
    report = check_merge(request_for(models[:2], method, glob=1.0))

    assert not {Code.MERGE_GIVES_A, Code.MERGE_GIVES_B} & set(codes(report.findings))


@pytest.mark.parametrize("text", ["global=1, mlp=0.8", "global=1, x_embedder=0.5"])
def test_a_component_or_a_group_with_another_weight_is_a_real_merge(
    models: list[Path], text: str
) -> None:
    from anima_merger.core.arch import detect_anima
    from anima_merger.core.io import read_header
    from anima_merger.core.weights_text import parse_weights

    profile = detect_anima(read_header(models[0])).profile
    weights = parse_weights(profile, text)

    report = check_merge(request_for(models[:2], weights=weights))

    assert Code.MERGE_GIVES_B not in codes(report.findings)


def test_new_blocks_kept_from_a_are_not_b_unchanged(tmp_path: Path) -> None:
    large = ckpt(tmp_path, "l.safetensors", blocks=40)
    small = ckpt(tmp_path, "s.safetensors", blocks=28, seed=2)

    report = check_merge(request_for([large, small], glob=1.0, new_blocks="keep_a"))

    assert Code.MERGE_GIVES_B not in codes(report.findings)
