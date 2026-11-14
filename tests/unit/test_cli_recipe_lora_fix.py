"""The `recipe` command for the recipe of a conflict fix: the full text."""

from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_recipe_format import recipe_lines
from anima_merger.cli_recipe_lora_fix import lora_fix_recipe_lines
from anima_merger.core.recipe_lora_fix import LoraFixRecipe, build_lora_fix_recipe
from tests.unit.test_recipe_lora_fix import fix_data


def lines(**changes: object) -> list[str]:
    recipe = build_lora_fix_recipe(**fix_data(**changes))
    return lora_fix_recipe_lines(recipe, Path("out.safetensors"))


def test_the_text_names_both_loras_with_their_hashes() -> None:
    hashed = build_lora_fix_recipe(**fix_data()).with_hashes(["ab" * 32, "cd" * 32])
    text = "\n".join(lora_fix_recipe_lines(hashed, Path("out.safetensors")))
    assert "Operation: LoRA conflict fix" in text
    assert (
        "Reference (kept as it is): style.safetensors  made for 28 blocks  sha256 " + "ab" * 32
        in text
    )
    assert (
        "LoRA fixed (written again): subject.safetensors  made for 28 blocks  sha256 " + "cd" * 32
        in text
    )
    assert "Generation of the fix: 28 blocks (both LoRAs, no remap)" in text


def test_the_text_shows_method_side_amount_directions_blocks_and_options() -> None:
    text = "\n".join(lines(side="input", amount=0.5, directions=4, blocks=[7, 3]))
    assert "Method: projection (NP-LoRA, arXiv 2511.11051)" in text
    assert "Side: input (only the down matrices were changed)" in text
    assert "Amount: 0.5" in text and "Directions: 4" in text
    assert "Blocks: 3, 7 (the other blocks were copied)" in text
    assert "Metadata option: first" in text and "Precision: keep" in text
    assert "recipe schema 5" in text and "App version: " in text


def test_the_defaults_are_every_block_all_directions_and_the_output_side() -> None:
    text = "\n".join(lines())
    assert "Side: output (only the up matrices were changed)" in text
    assert "Amount: 1" in text and "Directions: all" in text and "Blocks: every block" in text


def test_a_recipe_without_hashes_says_so() -> None:
    recipe = build_lora_fix_recipe(**fix_data())
    unhashed = recipe.with_hashes([None, None])
    text = "\n".join(lora_fix_recipe_lines(unhashed, Path("x.safetensors")))
    assert text.count("not hashed") == 2


def test_the_name_of_a_lora_is_shown_safely() -> None:
    recipe = build_lora_fix_recipe(**fix_data())
    assert isinstance(recipe, LoraFixRecipe)
    assert not any("\x1b" in line for line in recipe_lines(recipe, Path("a\x1b[0m.safetensors")))


def test_the_generic_recipe_text_uses_the_full_text() -> None:
    recipe = build_lora_fix_recipe(**fix_data())
    assert recipe_lines(recipe, Path("o.safetensors")) == lora_fix_recipe_lines(
        recipe, Path("o.safetensors")
    )


@pytest.mark.parametrize("guess", [True, False])
def test_a_guessed_generation_is_said(guess: bool) -> None:
    data = fix_data()
    data["reference"] = {**data["reference"], "source_assumed": guess}
    text = "\n".join(lora_fix_recipe_lines(build_lora_fix_recipe(**data), Path("o.safetensors")))
    assert ("made for 28 blocks (a guess from its blocks)" in text) is guess


def test_the_command_prints_the_recipe_of_a_written_fix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.compat_fix_helpers import run_fix, two_loras

    ref, fix = two_loras(tmp_path)
    _, out = run_fix(tmp_path, ref, fix, side="input")
    assert cli.main(["recipe", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Operation: LoRA conflict fix" in text and "Side: input" in text
    assert "ref.safetensors" in text and "fix.safetensors" in text
