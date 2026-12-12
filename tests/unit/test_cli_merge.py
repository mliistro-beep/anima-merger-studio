"""The `anima-merger merge` command, driven through main() on tiny synthetic checkpoints."""

from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_merge
from anima_merger.cli import main
from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.merge_ckpt import merge_checkpoints
from anima_merger.core.recipe import read_recipe
from tests.unit.merge_helpers import ckpt


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return ckpt(tmp_path, "a.safetensors", seed=1), ckpt(tmp_path, "b.safetensors", seed=2)


def test_merge_writes_the_output_with_its_recipe_and_reports_the_result(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "out.safetensors"
    code, out, err = _run(capsys, *pair, "--out", dest, "--weights", "global=0.25")
    assert (code, err) == (0, "")
    assert f"Written: {dest}" in out
    assert " blended, " in out and "copied as they are" in out and "kept from A" in out
    assert "recipe" in out.lower()
    recipe = read_recipe(read_header(dest))
    assert recipe is not None and recipe.method == "weighted_sum"
    assert [s.file_name for s in recipe.sources] == ["a.safetensors", "b.safetensors"]


def test_the_echo_of_what_was_understood_is_printed_before_the_work_starts(
    tmp_path: Path,
    pair: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = merge_checkpoints
    seen_before_work: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen_before_work.append(capsys.readouterr().out)
        return real(*args, **kwargs)

    monkeypatch.setattr(cli_merge, "merge_checkpoints", spy)
    dest = tmp_path / "out.safetensors"
    code, out, _ = _run(capsys, *pair, "--out", dest, "--weights", "blocks.0-3=0.7, global=0.2")
    assert code == 0
    (echo,) = seen_before_work
    assert "Merge: weighted_sum" in echo
    assert "  A: a.safetensors" in echo and "  B: b.safetensors" in echo
    # the weights come back in the named form, with the global weight first
    assert "  Weights: global=0.2, blocks.0-3=0.7" in echo
    assert f"  Output: {dest}" in echo
    assert "  Precision: keep" in echo and "  Output prefix: net." in echo
    assert "  New blocks: keep_a" in echo
    assert "Written:" not in echo and "Written:" in out


def test_the_echo_reads_a_plain_weight_list_back_in_the_named_form(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    profile = detect_anima(read_header(pair[0])).profile
    plain = ",".join(["0.5"] * len(profile.block_order))
    code, out, _ = _run(capsys, *pair, "--out", tmp_path / "o.safetensors", "--weights", plain)
    assert code == 0 and "blocks.0=0.5" in out


def test_nothing_found_prints_no_blank_lines(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(capsys, *pair, "--out", tmp_path / "o.safetensors", "--weights", "global=1")
    assert code == 0 and "" not in out.splitlines()


_METHOD_LINE = "Reliability of the method (the math, not how the images will look): certo"


def test_the_reliability_line_says_it_is_about_the_method_not_the_images(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = tmp_path / "o.safetensors"
    code, out, _ = _run(capsys, *pair, "--out", out_file, "--weights", "global=0.5")
    assert code == 0 and _METHOD_LINE in out
    assert "Reliability of weighted_sum" not in out
    assert "See the warnings above" not in out  # nothing was printed above


def test_with_warnings_printed_the_reliability_line_points_back_at_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big, small = ckpt(tmp_path, "big.safetensors", blocks=40), ckpt(tmp_path, "s.safetensors")
    code, out, _ = _run(
        capsys, big, small, "--out", tmp_path / "o.safetensors", "--weights", "global=1"
    )
    lines = out.splitlines()
    assert code == 0 and any(line.startswith("warning: ") for line in lines)
    assert lines[-1] == "See the warnings above for what is unverified."
    assert lines[-2] == _METHOD_LINE


def test_weights_that_give_b_unchanged_are_a_warning(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(capsys, *pair, "--out", tmp_path / "o.safetensors", "--weights", "global=1")

    assert code == 0
    assert any(line.startswith("warning: ") and "B unchanged" in line for line in out.splitlines())
