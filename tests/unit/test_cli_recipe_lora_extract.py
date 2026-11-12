"""The `recipe` command for the recipe of a LoRA extraction."""

from pathlib import Path

from anima_merger.cli_recipe_lora_extract import lora_extract_recipe_lines
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from tests.unit.test_recipe_lora_extract import extract_data


def lines(**changes: object) -> list[str]:
    recipe = LoraExtractRecipe.model_validate(extract_data(**changes))
    return lora_extract_recipe_lines(recipe, Path("out.safetensors"))


def test_the_text_names_the_operation_both_checkpoints_and_the_rule() -> None:
    text = "\n".join(lines())
    assert "Operation: LoRA extraction" in text
    assert "Base (A): base.safetensors  28 blocks  prefix net." in text
    assert (
        "Tuned (B): tuned.safetensors  28 blocks  prefix model.diffusion_model.  not hashed" in text
    )
    assert "Rank: fixed rank 32; energy kept 98.77%" in text
    assert "Modules: attention and MLP, adaLN" in text
    assert "Format: kohya" in text and "Precision: keep" in text
    assert "recipe schema 4" in text


def test_a_fixed_rank_without_energy_says_where_to_find_it() -> None:
    text = "\n".join(lines(energy_kept=None))
    assert (
        "Rank: fixed rank 32; energy kept: not recorded for a fixed rank; "
        "shown when the extraction ran"
    ) in text


def test_the_svd_settings_are_shown() -> None:
    text = "\n".join(lines())
    assert "SVD: mixed (exact for small modules, randomized for large ones)" in text
    assert "oversample 10, 4 power iterations, seed 20260612" in text


def test_a_dynamic_rule_and_an_unmeasured_energy() -> None:
    text = "\n".join(lines(rank_method="sv_fro", rank_param=0.95, rank=64, energy_kept=None))
    assert "Rank: sv_fro 0.95, at most 64 per module; energy kept not measured" in text


def test_every_group_has_its_words() -> None:
    text = "\n".join(lines(groups=["llm_adapter"]))
    assert "Modules: llm_adapter" in text
