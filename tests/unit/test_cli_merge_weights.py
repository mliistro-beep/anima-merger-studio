"""How `anima-merger merge` takes its weights: text, preset, seed; and what it refuses."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_recipe
from anima_merger.core.weights_presets import preset_weights, random_weights
from anima_merger.core.weights_text import format_weights
from tests.unit.merge_helpers import ckpt


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return ckpt(tmp_path, "a.safetensors", seed=1), ckpt(tmp_path, "b.safetensors", seed=2)


def test_a_preset_with_its_bounds_is_resolved_and_echoed_in_the_named_form(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    profile = detect_anima(read_header(pair[0])).profile
    expected = format_weights(preset_weights(profile, "ramp_up", low=0.2, high=0.8))
    code, out, _ = _run(
        capsys, *pair, "--out", tmp_path / "o.safetensors",
        "--preset", "ramp_up", "--low", "0.2", "--high", "0.8",
    )  # fmt: skip
    assert code == 0 and f"  Weights: {expected}" in out


def test_a_preset_without_bounds_uses_zero_to_one(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    profile = detect_anima(read_header(pair[0])).profile
    expected = format_weights(preset_weights(profile, "final_blocks"))
    code, out, _ = _run(
        capsys, *pair, "--out", tmp_path / "o.safetensors", "--preset", "final_blocks"
    )
    assert code == 0 and f"  Weights: {expected}" in out


def test_a_random_seed_gives_the_same_weights_and_is_stored_in_the_recipe(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    profile = detect_anima(read_header(pair[0])).profile
    expected = format_weights(random_weights(profile, 7, low=0.1, high=0.9))
    dest = tmp_path / "o.safetensors"
    code, out, _ = _run(
        capsys, *pair, "--out", dest, "--random-seed", "7", "--low", "0.1", "--high", "0.9"
    )
    assert code == 0 and f"  Weights: {expected}" in out and "  Seed: 7" in out
    recipe = read_recipe(read_header(dest))
    assert recipe is not None and recipe.seed == 7


def test_the_three_ways_to_give_weights_exclude_each_other(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "o.safetensors"
    for extra in (
        ["--weights", "global=0.5", "--preset", "flat"],
        ["--weights", "global=0.5", "--random-seed", "1"],
        ["--preset", "flat", "--random-seed", "1"],
    ):
        code, _, err = _run(capsys, *pair, "--out", out_file, *extra)
        assert code == 2 and "not allowed with argument" in err
    assert not out_file.exists()


@pytest.mark.parametrize(
    "bounds", [["--low", "0"], ["--high", "1"], ["--low", "0.2", "--high", "1"]]
)
def test_low_and_high_need_a_preset_or_a_seed(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str], bounds: list[str]
) -> None:
    code, _, err = _run(capsys, *pair, "--out", tmp_path / "o", "--weights", "global=0.5", *bounds)
    assert code == 2 and "--preset or --random-seed" in err


@pytest.mark.parametrize(
    ("extra", "expected"),
    [
        (["--weights", "global=0,5"], "decimal separator"),
        (["--weights", "blocks.99=0.5"], "blocks"),
        (["--random-seed", "-3"], "negative seed"),
        (["--random-seed", "1", "--low", "0.9", "--high", "0.1"], "above the upper"),
    ],
)
def test_weights_that_the_core_refuses_are_exit_1_with_its_message(
    tmp_path: Path,
    pair: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
    expected: str,
) -> None:
    dest = tmp_path / "o.safetensors"
    code, out, err = _run(capsys, *pair, "--out", dest, *extra)
    assert code == 1 and out == "" and expected in err and "Traceback" not in err
    assert not dest.exists()


def test_flat_uses_only_high_so_low_is_refused_with_it(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "o.safetensors"
    code, _, err = _run(capsys, *pair, "--out", dest, "--preset", "flat", "--low", "0.2")
    assert code == 2 and "flat" in err and "--high" in err and "--low" in err
    assert not dest.exists()
    profile = detect_anima(read_header(pair[0])).profile
    expected = format_weights(preset_weights(profile, "flat", high=0.4))
    code, out, _ = _run(capsys, *pair, "--out", dest, "--preset", "flat", "--high", "0.4")
    assert code == 0 and f"  Weights: {expected}" in out


def test_a_preset_with_low_above_high_is_refused_with_the_core_message(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(
        capsys, *pair, "--out", tmp_path / "o.safetensors",
        "--preset", "ramp_up", "--low", "0.9", "--high", "0.1",
    )  # fmt: skip
    assert code == 1 and out == "" and "above the upper" in err and "ramp_down" in err
