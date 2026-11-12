"""`lora-merge --mode svd` with a rank rule: the rule in the echo, the ranks, the recipe."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.lora_merge import merge_loras
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from tests.unit.lora_merge_helpers import entry, make_lora, module_ranks, request_for


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["lora-merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def two(tmp_path: Path) -> tuple[Path, Path, Path]:
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    a = make_lora(tmp_path / "in", "a.safetensors", rank=3, seed=1)
    b = make_lora(tmp_path / "in", "b.safetensors", rank=4, seed=2)
    return a, b, tmp_path / "out" / "m.safetensors"


def test_a_dynamic_rule_is_in_the_echo_the_ranks_and_the_recipe(
    two: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    a, b, dest = two
    code, out, err = run(capsys, "--out", dest, "--lora", a, "--lora", b, "--mode", "svd",
                         "--rank", "7", "--rank-method", "sv_fro",
                         "--rank-param", "0.6")  # fmt: skip
    assert (code, err) == (0, "")
    assert "  Mode: svd, sv_fro 0.6, at most 7 per module" in out
    ranks = sorted(set(module_ranks(dest).values()))
    assert f"Ranks of the modules: min {ranks[0]}, median " in out and f", max {ranks[-1]}" in out
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraMergeRecipe) and "sv_fro" in recipe.to_json()


def test_the_output_is_byte_identical_to_the_core_with_the_same_rule(
    two: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    a, b, dest = two
    assert run(capsys, "--out", dest, "--lora", a, "--lora", b, "--mode", "svd", "--rank", "7",
               "--rank-method", "sv_ratio", "--rank-param", "2")[0] == 0  # fmt: skip
    expected = dest.with_name("core.safetensors")
    rule = RankRule(RankMethod.SV_RATIO, 2.0, 7)
    merge_loras(
        request_for([entry(a), entry(b)], mode="svd", rank_rule=rule), expected, protected=[]
    )
    assert dest.read_bytes() == expected.read_bytes()


def test_the_energy_warning_names_the_rule(
    two: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    a, b, dest = two
    code, out, _ = run(capsys, "--out", dest, "--lora", a, "--lora", b, "--mode", "svd",
                       "--rank", "2", "--rank-method", "sv_fro",
                       "--rank-param", "0.99")  # fmt: skip
    assert code == 0 and "With sv_fro 0.99, at most 2 per module" in out


def test_an_explicit_fixed_method_changes_nothing(
    two: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    a, b, dest = two
    base = ["--lora", str(a), "--lora", str(b), "--mode", "svd", "--rank", "2", "--no-hash"]
    code, plain, _ = run(capsys, "--out", dest, *base)
    assert code == 0
    other = dest.with_name("n.safetensors")
    code, explicit, _ = run(capsys, "--out", other, *base, "--rank-method", "fixed")
    assert code == 0 and "Mode: svd at rank 2" in explicit
    assert dest.read_bytes() == other.read_bytes()
    assert "Rank of every module: 2" in explicit


def test_the_space_line_says_at_most_with_a_rule_and_not_without(
    two: tuple[Path, Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    a, b, dest = two
    base = [
        "--out",
        str(dest),
        "--lora",
        str(a),
        "--lora",
        str(b),
        "--mode",
        "svd",
        "--rank",
        "7",
        "--check",
    ]
    code, with_rule, _ = run(capsys, *base, "--rank-method", "sv_fro", "--rank-param", "0.9")
    assert code == 0 and "Disk space: the merged LoRA needs at most about " in with_rule
    code, plain, _ = run(capsys, *base)
    assert code == 0 and "Disk space: the merged LoRA needs about " in plain
