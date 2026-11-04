"""Usage errors of `anima-merger merge` (exit code 2): nothing is read, nothing is written."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from tests.unit.merge_helpers import ckpt


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def three(tmp_path: Path) -> tuple[Path, Path, Path]:
    a, b, c = (ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("abc", 1))
    return a, b, c


@pytest.mark.parametrize("method", ["weighted_sum", "add_difference", "slerp"])
def test_weights_are_required_for_the_methods_that_cannot_guess_them(
    tmp_path: Path,
    three: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    method: str,
) -> None:
    models = three if method == "add_difference" else three[:2]
    code, out, err = _run(capsys, *models, "--out", tmp_path / "o.safetensors", "--method", method)
    assert code == 2 and out == ""
    assert "--weights" in err and "--preset" in err and "--random-seed" in err
    assert "global=0.5" in err  # the hint shows an example to copy
    assert not (tmp_path / "o.safetensors").exists()


@pytest.mark.parametrize(
    ("method", "count"), [("cosine_a", 2), ("cosine_b", 2), ("model_stock", 3)]
)
def test_automatic_methods_default_to_the_full_automatic_result(
    tmp_path: Path,
    three: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    method: str,
    count: int,
) -> None:
    models = three[:count]
    code, out, _ = _run(capsys, *models, "--out", tmp_path / "o.safetensors", "--method", method)
    assert code == 0 and "Weights: global=1.0" in out


@pytest.mark.parametrize(
    ("method", "count", "expected"),
    [
        ("weighted_sum", 3, "exactly 2 models (A, B)"),
        ("weighted_sum", 1, "exactly 2 models (A, B)"),
        ("add_difference", 2, "exactly 3 models (A, B, C)"),
        ("model_stock", 2, "at least 3 models"),
    ],
)
def test_the_wrong_number_of_models_is_a_usage_error_that_says_what_is_expected(
    tmp_path: Path,
    three: tuple[Path, Path, Path],
    capsys: pytest.CaptureFixture[str],
    method: str,
    count: int,
    expected: str,
) -> None:
    models = (three * 2)[:count]
    code, _, err = _run(
        capsys, *models, "--out", tmp_path / "o.safetensors", "--method", method,
        "--weights", "global=0.5",
    )  # fmt: skip
    assert code == 2 and expected in err and method in err


def test_an_unknown_method_is_a_usage_error_listing_the_choices(
    tmp_path: Path, three: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _run(capsys, *three[:2], "--out", tmp_path / "o", "--method", "average")
    assert code == 2 and "weighted_sum" in err and "model_stock" in err


def test_out_is_required_even_to_check(
    three: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _run(capsys, *three[:2], "--weights", "global=0.5", "--check")
    assert code == 2 and "--out" in err
