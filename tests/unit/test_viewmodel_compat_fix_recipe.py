"""Loading the recipe of a fixed LoRA back into the Fix conflict form."""

import os
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.precision import Precision
from anima_merger.viewmodel.compat_fix_form import CompatFixForm, compat_fix_args
from anima_merger.viewmodel.compat_fix_recipe import apply_recipe, load_recipe, recipe_message
from anima_merger.viewmodel.merge_recipe import RecipeLoadError
from tests.unit.compat_fix_helpers import run_fix, two_loras
from tests.unit.lora_resize_helpers import fixed, resize


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return two_loras(folder)


def fixed_file(tmp_path: Path, pair: tuple[Path, Path], **options: Any) -> Path:
    folder = tmp_path / "made"
    folder.mkdir(exist_ok=True)
    return run_fix(folder, *pair, **options)[1]


def test_the_default_fix_is_read_back(tmp_path: Path, pair: tuple[Path, Path]) -> None:
    reference, fix = pair

    loaded = load_recipe(str(fixed_file(tmp_path, pair)), (reference.parent,))

    assert loaded.reference.path == reference and loaded.fix.path == fix
    assert loaded.reference.sha256 == sha256_of_file(reference)
    assert [s.role for s in loaded.sources()] == ["reference", "LoRA to fix"]
    assert (loaded.amount, loaded.side, loaded.directions, loaded.blocks) == ("1", "output", "", "")
    assert (loaded.metadata, loaded.precision, loaded.no_hash) == ("first", "keep", False)
    assert (loaded.reference_blocks, loaded.fix_blocks) == ("", "")  # guesses are not kept
    assert loaded.target_blocks == 28


def test_every_option_comes_back(tmp_path: Path, pair: tuple[Path, Path]) -> None:
    made = fixed_file(
        tmp_path,
        pair,
        amount=0.33,
        side="input",
        directions=2,
        blocks=frozenset({0, 1, 2, 5}),
        precision=Precision.FP32,
        metadata=MetadataMode.MINIMAL,
        hash_sources=False,
        reference_source_blocks=28,
        fix_source_blocks=28,
    )

    loaded = load_recipe(str(made), (pair[0].parent,))

    assert (loaded.amount, loaded.side, loaded.directions) == ("0.33", "input", "2")
    assert loaded.blocks == "0-2, 5"
    assert (loaded.metadata, loaded.precision, loaded.no_hash) == ("minimal", "fp32", True)
    assert (loaded.reference_blocks, loaded.fix_blocks) == ("28", "28")


def test_applying_keeps_the_output_and_the_json_and_the_command_takes_it(
    tmp_path: Path, pair: tuple[Path, Path]
) -> None:
    made = fixed_file(tmp_path, pair, amount=0.5, blocks=frozenset({1, 3}))
    form = CompatFixForm(out=str(tmp_path / "new.safetensors"), json=str(tmp_path / "r.json"))

    filled = apply_recipe(form, load_recipe(str(made), (pair[0].parent,)))

    assert filled.reference == str(pair[0]) and filled.fix == str(pair[1])
    assert filled.out == form.out and filled.json == form.json
    assert "--amount=0.5" in compat_fix_args(filled)
    assert "--blocks=1,3" in compat_fix_args(filled)


def test_files_not_found_leave_their_field_empty(tmp_path: Path, pair: tuple[Path, Path]) -> None:
    made = fixed_file(tmp_path, pair)
    for source in pair:
        os.remove(source)

    loaded = load_recipe(str(made))
    filled = apply_recipe(CompatFixForm(reference="old", fix="old"), loaded)

    assert loaded.reference.path is None and loaded.fix.path is None
    assert (filled.reference, filled.fix) == ("", "")
    assert "Not found" in recipe_message(loaded)


def test_the_message_says_what_was_loaded(tmp_path: Path, pair: tuple[Path, Path]) -> None:
    made = fixed_file(tmp_path, pair, amount=0.33)

    text = recipe_message(load_recipe(str(made), (pair[0].parent,)), ["extra line."])

    assert "'fix.safetensors' was fixed against 'ref.safetensors'" in text
    assert "amount 0.33" in text and "28 blocks" in text and text.endswith("extra line.")


def test_the_recipe_of_another_operation_names_the_right_page(
    tmp_path: Path, pair: tuple[Path, Path]
) -> None:
    resized = resize(tmp_path, pair[1], fixed(2))[1]

    with pytest.raises(RecipeLoadError) as caught:
        load_recipe(str(resized))

    assert "not a conflict fix" in str(caught.value)
    assert "Open the page that made the file" in str(caught.value)


def test_a_file_without_a_recipe_is_told(pair: tuple[Path, Path]) -> None:
    with pytest.raises(RecipeLoadError) as caught:
        load_recipe(str(pair[0]))

    assert "has no recipe" in str(caught.value)
