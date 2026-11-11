"""`lora-merge` block weights: they are for the generation the merge ends in, known after the
LoRAs are recognized."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.lora_merge_helpers import make_lora


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["lora-merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def plain_list(blocks: int) -> str:
    return ",".join(["0.5"] * len(build_profile(GENERATIONS[blocks]).block_order))


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    small = make_lora(tmp_path / "in", "small28.safetensors", blocks=28)
    large = make_lora(tmp_path / "in", "large40.safetensors", blocks=40, seed=2)
    return small, large


def test_weights_for_the_target_generation_are_accepted_for_every_lora(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    small, large = pair
    dest = tmp_path / "out" / "o.safetensors"
    code, out, err = run(
        capsys, "--out", dest,
        "--lora", small, "--weights", plain_list(40), "--source-blocks", "28",
        "--lora", large, "--weights", "blocks.30-39=0.5",
    )  # fmt: skip
    assert (code, err) == (0, "")
    assert "(40 blocks)" in out and "made for 28 blocks (as you said)" in out
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraMergeRecipe) and recipe.target_blocks == 40


def test_weights_written_for_the_small_generation_are_refused_naming_both_loras(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    small, large = pair
    code, out, err = run(
        capsys, "--out", tmp_path / "out" / "o.safetensors",
        "--lora", small, "--weights", plain_list(28),
        "--lora", large,
    )  # fmt: skip
    assert code == 1 and out == ""
    assert "LoRA 1 (small28.safetensors)" in err and "expected 44 values, found 32" in err
    assert "merge ends in 40 blocks because of LoRA 2 (large40.safetensors)" in err
    assert "weights must be written for 40 blocks" in err
    assert names_in_dir(tmp_path / "out") == []


def test_a_typo_is_a_plain_error_even_when_the_generations_differ(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    small, large = pair
    code, _, err = run(
        capsys, "--out", tmp_path / "out" / "o.safetensors",
        "--lora", small, "--lora", large, "--weights", "blocks.45=1",
    )  # fmt: skip
    assert code == 1 and "LoRA 2 (large40.safetensors)" in err
    assert err.count("large40.safetensors") == 1 and "merge ends in" not in err


def test_a_typo_for_the_small_lora_does_not_blame_the_generation(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    small, large = pair
    code, _, err = run(
        capsys, "--out", tmp_path / "out" / "o.safetensors",
        "--lora", small, "--weights", "mlpp=1", "--lora", large,
    )  # fmt: skip
    assert code == 1 and "LoRA 1 (small28.safetensors)" in err and "merge ends in" not in err


def test_a_typo_in_a_single_lora_merge_has_no_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "in").mkdir()
    a = make_lora(tmp_path / "in", "a.safetensors")
    code, _, err = run(
        capsys, "--out", tmp_path / "o.safetensors", "--lora", a, "--weights", "blocks.99=1"
    )
    assert code == 1 and "LoRA 1 (a.safetensors)" in err
    assert err.count("a.safetensors") == 1 and "merge ends in" not in err


def test_without_weights_every_lora_gets_global_1(
    tmp_path: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    small, large = pair
    code, out, _ = run(capsys, "--out", tmp_path / "out" / "o.safetensors", "--lora", small,
                       "--lora", large, "--check")  # fmt: skip
    assert code == 0 and out.count("    Weights: global=1.0\n") == 2


def test_a_weights_error_does_not_hide_a_file_that_cannot_be_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(
        capsys, "--out", tmp_path / "o.safetensors", "--lora", tmp_path / "no.safetensors"
    )
    assert code == 1 and "LoRA 1 (no.safetensors)" in err and "was not found" in err
