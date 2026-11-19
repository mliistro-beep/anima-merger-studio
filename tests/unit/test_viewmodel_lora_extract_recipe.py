"""Loading the recipe of an extracted LoRA back into the Extract LoRA form."""

from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.lora_extract_request import ExtractGroup
from anima_merger.core.lora_rank_rules import RankMethod
from anima_merger.core.precision import Precision
from anima_merger.viewmodel.lora_extract_form import LoraExtractForm
from anima_merger.viewmodel.lora_extract_recipe import (
    LoadedLoraExtractRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.merge_recipe import RecipeLoadError
from tests.unit.lora_extract_helpers import extract, fixed, pair, rule
from tests.unit.lora_merge_helpers import make_lora
from tests.unit.lora_resize_helpers import resize


@pytest.fixture
def models(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return pair(folder)


def extracted(tmp_path: Path, models: tuple[Path, Path], rule_: Any = None, **options: Any) -> Path:
    folder = tmp_path / "made"
    folder.mkdir(exist_ok=True)
    return extract(folder, models[0], models[1], rule_ or fixed(4), **options)[1]


def test_a_fixed_rank_is_read_back(tmp_path: Path, models: tuple[Path, Path]) -> None:
    loaded = load_recipe(str(extracted(tmp_path, models)), (models[0].parent,))

    assert (loaded.base.path, loaded.tuned.path) == models
    assert loaded.base.sha256 == sha256_of_file(models[0])
    assert loaded.tuned.sha256 == sha256_of_file(models[1])
    assert (loaded.rank, loaded.rank_method, loaded.rank_param) == ("4", "fixed", "")
    assert (loaded.adaln, loaded.llm_adapter) == (False, False)
    assert (loaded.file_format, loaded.precision, loaded.no_hash) == ("kohya", "keep", False)
    assert [s.file_name for s in loaded.sources()] == ["base.safetensors", "tuned.safetensors"]


def test_a_rank_rule_the_groups_and_the_options_come_back(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    path = extracted(
        tmp_path,
        models,
        rule(RankMethod.SV_FRO, 0.95, 6),
        include=frozenset({ExtractGroup.ATTN_MLP, ExtractGroup.ADALN}),
        file_format="peft",
        precision=Precision.BF16,
        hash_sources=False,
    )

    loaded = load_recipe(str(path), (models[0].parent,))

    assert (loaded.rank, loaded.rank_method, loaded.rank_param) == ("6", "sv_fro", "0.95")
    assert (loaded.adaln, loaded.llm_adapter) == (True, False)
    assert (loaded.file_format, loaded.precision, loaded.no_hash) == ("peft", "bf16", True)


def test_a_whole_number_rule_parameter_is_written_without_a_point(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    path = extracted(tmp_path, models, rule(RankMethod.SV_RATIO, 2, 6))

    assert load_recipe(str(path)).rank_param == "2"


def test_the_checkpoints_are_looked_for_beside_the_recipe_too(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    folder = models[0].parent
    path = extract(folder, models[0], models[1], fixed(2), name="beside.safetensors")[1]

    loaded = load_recipe(str(path))

    assert (loaded.base.path, loaded.tuned.path) == models


def test_checkpoints_not_found_are_told_and_leave_their_fields_empty(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    loaded = load_recipe(str(extracted(tmp_path, models)))  # not in the folder of the recipe
    form = apply_recipe(LoraExtractForm(base="/old.safetensors", out="/keep.safetensors"), loaded)

    assert loaded.base.path is None and loaded.tuned.path is None
    assert (form.base, form.tuned, form.out) == ("", "", "/keep.safetensors")
    message = recipe_message(loaded)
    assert "Not found: 'base.safetensors', 'tuned.safetensors'" in message
    assert "extracted at rank 4, from the base 'base.safetensors'" in message


def test_apply_puts_every_setting_and_keeps_the_output_and_the_table(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    loaded = load_recipe(
        str(extracted(tmp_path, models, rule(RankMethod.SV_FRO, 0.9, 8))), (models[0].parent,)
    )
    before = LoraExtractForm(out="/o.safetensors", csv="/t.csv", llm_adapter=True)

    form = apply_recipe(before, loaded)

    assert (form.base, form.tuned) == tuple(str(path) for path in models)
    assert (form.rank, form.rank_method, form.rank_param) == ("8", "sv_fro", "0.9")
    assert not form.llm_adapter and (form.out, form.csv) == ("/o.safetensors", "/t.csv")
    assert "with the rank rule sv_fro 0.9, at most rank 8 per module" in recipe_message(loaded)
    assert "found by name only: their hashes are being compared" in recipe_message(loaded)


def test_a_recipe_without_hashes_says_nothing_proves_the_files(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    loaded = load_recipe(str(extracted(tmp_path, models, hash_sources=False)), (models[0].parent,))

    assert "nothing proves that they are the same files" in recipe_message(loaded, ["Extra."])
    assert recipe_message(loaded, ["Extra."]).endswith(" Extra.")


def test_the_recipe_of_another_operation_is_refused(tmp_path: Path) -> None:
    source = make_lora(tmp_path, "style.safetensors", rank=4, seed=2)
    made = tmp_path / "made"
    made.mkdir()
    resized = resize(made, source, fixed(2))[1]

    with pytest.raises(RecipeLoadError) as caught:
        load_recipe(str(resized))

    assert "is not a LoRA extraction" in str(caught.value)
    assert "Open the page that made the file" in str(caught.value)


def test_a_file_without_a_recipe_is_refused(tmp_path: Path) -> None:
    plain = make_lora(tmp_path, "plain.safetensors", rank=2, seed=1)

    with pytest.raises(RecipeLoadError):
        load_recipe(str(plain))


def test_the_loaded_recipe_is_frozen(tmp_path: Path, models: tuple[Path, Path]) -> None:
    loaded = load_recipe(str(extracted(tmp_path, models)))

    assert isinstance(loaded, LoadedLoraExtractRecipe)
    with pytest.raises(AttributeError):
        loaded.rank = "9"  # type: ignore[misc]


def test_two_checkpoints_of_the_same_name_leave_the_tuned_one_to_choose(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    import shutil

    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir()
    second.mkdir()
    base = shutil.copy(models[0], first / "model.safetensors")
    tuned = shutil.copy(models[1], second / "model.safetensors")
    made = extract(first, Path(base), Path(tuned), fixed(2), name="diff.safetensors")[1]

    loaded = load_recipe(str(made))
    form = apply_recipe(LoraExtractForm(), loaded)
    message = recipe_message(loaded)

    assert loaded.base.path == Path(base) and loaded.tuned.path is None
    assert (form.base, form.tuned) == (str(base), "")
    assert "have the same name, 'model.safetensors'" in message
    assert "the tuned checkpoint was left empty. Choose it by hand." in message
    assert "Not found" not in message
