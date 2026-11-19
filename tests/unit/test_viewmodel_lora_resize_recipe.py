"""Loading the recipe of a resized LoRA back into the Resize LoRA form."""

import os
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.precision import Precision
from anima_merger.viewmodel.lora_resize_form import LoraResizeForm
from anima_merger.viewmodel.lora_resize_recipe import (
    LoadedLoraResizeRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.merge_recipe import RecipeLoadError, hash_warning
from tests.unit.bake_helpers import bake, make_checkpoint
from tests.unit.bake_helpers import entry as bake_entry
from tests.unit.lora_merge_helpers import entry, make_lora, merge
from tests.unit.lora_resize_helpers import fixed, resize, sv_fro
from tests.unit.merge_helpers import ckpt
from tests.unit.merge_helpers import merge as merge_checkpoints


@pytest.fixture
def source(tmp_path: Path) -> Path:
    folder = tmp_path / "models"
    folder.mkdir()
    return make_lora(folder, "style.safetensors", rank=6, seed=2)


def resized(tmp_path: Path, source: Path, rule: Any = None, **options: Any) -> Path:
    folder = tmp_path / "made"
    folder.mkdir(exist_ok=True)
    return resize(folder, source, rule or fixed(4), **options)[1]


def test_a_fixed_rank_is_read_back(tmp_path: Path, source: Path) -> None:
    loaded = load_recipe(str(resized(tmp_path, source)), (source.parent,))

    assert loaded.lora.path == source and loaded.lora.file_name == "style.safetensors"
    assert loaded.lora.sha256 == sha256_of_file(source)
    assert (loaded.rank, loaded.rank_method, loaded.rank_param) == ("4", "fixed", "")
    assert loaded.target_blocks == 28 and loaded.source_blocks == ""  # a guess is not kept
    assert (loaded.no_te, loaded.metadata, loaded.file_format) == (False, "first", "kohya")
    assert loaded.precision == "keep" and not loaded.no_hash
    assert [s.role for s in loaded.sources()] == ["LoRA"]


def test_a_rank_rule_and_its_maximum_come_back(tmp_path: Path, source: Path) -> None:
    loaded = load_recipe(str(resized(tmp_path, source, sv_fro(0.95, 5))), (source.parent,))

    assert (loaded.rank, loaded.rank_method, loaded.rank_param) == ("5", "sv_fro", "0.95")


def test_a_whole_number_rule_parameter_is_written_without_a_point(
    tmp_path: Path, source: Path
) -> None:
    from anima_merger.core.lora_rank_rules import RankMethod, RankRule

    rule = RankRule(RankMethod.SV_RATIO, 2, 6)

    assert load_recipe(str(resized(tmp_path, source, rule))).rank_param == "2"


def test_the_generation_given_comes_back_and_the_options_and_the_hash_too(
    tmp_path: Path, source: Path
) -> None:
    made = resized(
        tmp_path,
        source,
        source_blocks=40,
        include_text_encoder=False,
        metadata=_metadata("minimal"),
        file_format="peft",
        precision=Precision.BF16,
        hash_sources=False,
    )

    loaded = load_recipe(str(made))

    assert loaded.source_blocks == "40" and loaded.target_blocks == 40
    assert loaded.no_te and loaded.metadata == "minimal" and loaded.file_format == "peft"
    assert loaded.precision == "bf16" and loaded.no_hash and loaded.lora.sha256 is None


def _metadata(name: str) -> Any:
    from anima_merger.core.lora_merge_request import MetadataMode

    return MetadataMode(name)


def test_the_file_is_looked_for_in_the_given_folders_first_then_beside_the_recipe(
    tmp_path: Path, source: Path
) -> None:
    made = resized(tmp_path, source)

    assert load_recipe(str(made)).lora.path is None
    os.link(source, made.parent / source.name)
    assert load_recipe(str(made)).lora.path == made.parent / source.name
    other = tmp_path / "other"
    other.mkdir()
    (other / source.name).write_bytes(b"x")
    assert load_recipe(str(made), (other,)).lora.path == other / source.name


def test_a_file_that_is_gone_is_reported_not_guessed(tmp_path: Path, source: Path) -> None:
    message = recipe_message(load_recipe(str(resized(tmp_path, source))))

    assert "Not found: 'style.safetensors'" in message and "by name" not in message
    assert message.startswith("Loaded the recipe of 'out.safetensors'")


def test_a_file_found_is_a_name_match_and_the_message_says_the_hash_is_compared(
    tmp_path: Path, source: Path
) -> None:
    loaded = load_recipe(str(resized(tmp_path, source)), (source.parent,))

    message = recipe_message(loaded, ["More."])

    assert "compared with the recipe in the background" in message and message.endswith("More.")
    assert "rank 4" in message and "28 blocks" in message
    assert hash_warning(loaded.lora, "0" * 64) is not None


def test_a_recipe_without_a_hash_says_nothing_proves_the_file(tmp_path: Path, source: Path) -> None:
    made = resized(tmp_path, source, hash_sources=False)

    message = recipe_message(load_recipe(str(made), (source.parent,)))

    assert "no hash, so nothing proves" in message


def test_the_message_names_the_rule_when_there_is_one(tmp_path: Path, source: Path) -> None:
    made = resized(tmp_path, source, sv_fro(0.9, 5))

    message = recipe_message(load_recipe(str(made)))

    assert "sv_fro 0.9" in message and "at most rank 5" in message


def test_applying_fills_the_form_and_keeps_the_output_and_the_table(
    tmp_path: Path, source: Path
) -> None:
    loaded = load_recipe(
        str(resized(tmp_path, source, sv_fro(0.9, 5), file_format="peft", source_blocks=28)),
        (source.parent,),
    )
    form = LoraResizeForm(
        lora="/old.safetensors", out="/keep/out.safetensors", csv="/keep/t.csv", no_te=True
    )

    applied = apply_recipe(form, loaded)

    assert applied.lora == str(source) and applied.source_blocks == "28"
    assert (applied.rank, applied.rank_method, applied.rank_param) == ("5", "sv_fro", "0.9")
    assert (applied.file_format, applied.metadata, applied.precision) == ("peft", "first", "keep")
    assert (applied.no_te, applied.no_hash) == (False, False)
    assert applied.out == "/keep/out.safetensors" and applied.csv == "/keep/t.csv"


def test_applying_leaves_a_missing_file_empty_but_keeps_its_options(
    tmp_path: Path, source: Path
) -> None:
    applied = apply_recipe(LoraResizeForm(), load_recipe(str(resized(tmp_path, source))))

    assert applied.lora == "" and applied.rank == "4"


def test_a_file_without_a_recipe_says_so_in_plain_words(tmp_path: Path) -> None:
    plain = ckpt(tmp_path, "plain.safetensors")

    with pytest.raises(RecipeLoadError, match="no recipe") as error:
        load_recipe(str(plain))

    assert "Anima Merger Studio" in str(error.value)


def test_the_recipe_of_another_operation_is_not_a_lora_resize(tmp_path: Path, source: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    _, checkpoint_merge = merge_checkpoints(
        folder, [ckpt(folder, "a.safetensors"), ckpt(folder, "b.safetensors", seed=2)]
    )
    base = make_checkpoint(folder, "base.safetensors")
    baked = bake(folder, base, [bake_entry(base, source)], name="baked.safetensors")[1]
    lora_merged = merge(folder, [entry(source), entry(source)], name="lm.safetensors")[1]

    for other in (checkpoint_merge, baked, lora_merged):
        with pytest.raises(RecipeLoadError, match="not a LoRA resize") as error:
            load_recipe(str(other))
        assert "Open the page that made the file" in str(error.value)


def test_a_path_that_is_not_a_model_file_is_told(tmp_path: Path) -> None:
    with pytest.raises(RecipeLoadError, match="does not exist"):
        load_recipe(str(tmp_path / "missing.safetensors"))


def test_the_loaded_recipe_is_a_frozen_value(tmp_path: Path, source: Path) -> None:
    loaded = load_recipe(str(resized(tmp_path, source)))

    assert isinstance(loaded, LoadedLoraResizeRecipe)
    with pytest.raises(AttributeError):
        loaded.rank = "9"  # type: ignore[misc]
