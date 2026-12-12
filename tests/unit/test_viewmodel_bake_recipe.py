"""Loading the recipe of a baked file back into the Bake form."""

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.weights_text import parse_weights
from anima_merger.viewmodel.bake_form import BakeForm, BakeLoraRow
from anima_merger.viewmodel.bake_recipe import (
    LoadedBakeRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
    strength_text,
)
from anima_merger.viewmodel.merge_recipe import RecipeLoadError, hash_warning
from tests.synthetic import write_checkpoint
from tests.unit.bake_helpers import bake, entry, make_checkpoint, make_lora
from tests.unit.merge_helpers import ckpt, merge


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, Path, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return (
        make_checkpoint(folder, "base.safetensors"),
        make_lora(folder, "style.safetensors", seed=2),
        make_lora(folder, "face.safetensors", seed=3, blocks=28),
    )


def baked(tmp_path: Path, sources: tuple[Path, Path, Path], **options: Any) -> Path:
    base, style, face = sources
    folder = tmp_path / "made"
    folder.mkdir(exist_ok=True)
    weights = parse_weights(build_profile(GENERATIONS[28]), "global=0.5, blocks.0-3=0.25")
    entries = [entry(base, style, 0.8, weights, 28), entry(base, face, -0.5)]
    return bake(folder, base, entries, **options)[1]


def test_the_recipe_of_a_bake_is_read_back(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    made = baked(tmp_path, sources)

    loaded = load_recipe(str(made), (sources[0].parent,))

    assert loaded.checkpoint.path == sources[0] and loaded.block_count == 28
    assert [item.ref.path for item in loaded.loras] == [sources[1], sources[2]]
    assert [item.strength for item in loaded.loras] == ["0.8", "-0.5"]
    assert loaded.loras[0].weights == "global=0.5, blocks.0-3=0.25"
    assert loaded.loras[1].weights == ""  # every block fully: the default is not written
    assert loaded.precision == "keep" and not loaded.keep_prefix and not loaded.no_hash
    assert [s.role for s in loaded.sources()] == ["checkpoint", "LoRA 1", "LoRA 2"]


def test_the_source_blocks_come_back_only_when_they_were_not_a_guess(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    loaded = load_recipe(str(baked(tmp_path, sources)), (sources[0].parent,))

    assert [item.source_blocks for item in loaded.loras] == ["28", ""]


def test_the_options_and_the_hashes_come_back(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    hashed = load_recipe(str(baked(tmp_path, sources)), (sources[0].parent,))
    plain = load_recipe(
        str(baked(tmp_path, sources, name="b.safetensors", precision=None, hash_sources=False)),
        (sources[0].parent,),
    )

    assert hashed.checkpoint.sha256 == sha256_of_file(sources[0])
    assert hashed.checkpoint.block_count == 28 and hashed.loras[0].ref.block_count is None
    assert plain.no_hash and plain.loras[0].ref.sha256 is None


def test_a_prefix_that_is_not_the_default_is_a_kept_prefix(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    base = make_checkpoint(folder, "b.safetensors", prefix="model.diffusion_model.")
    lora = make_lora(folder, "l.safetensors")
    kept = bake(folder, base, [entry(base, lora)], name="k.safetensors", output_prefix=None)[1]
    renamed = bake(folder, base, [entry(base, lora)], name="r.safetensors", output_prefix="net.")[1]

    assert load_recipe(str(kept)).keep_prefix
    assert not load_recipe(str(renamed)).keep_prefix


def test_the_files_are_looked_for_beside_the_recipe_without_other_folders(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    made = baked(tmp_path, sources)

    assert load_recipe(str(made)).checkpoint.path is None
    for source in sources:
        os.link(source, made.parent / source.name)
    assert load_recipe(str(made)).checkpoint.path == made.parent / sources[0].name


def test_the_folders_of_the_files_already_chosen_come_first_and_links_are_skipped(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    made = baked(tmp_path, sources)
    other = tmp_path / "other"
    other.mkdir()
    (other / sources[0].name).write_bytes(b"x")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / sources[1].name).symlink_to(sources[1])

    loaded = load_recipe(str(made), (other, linked, sources[0].parent))

    assert loaded.checkpoint.path == other / sources[0].name
    assert loaded.loras[0].ref.path == sources[1]


def test_a_file_that_is_gone_is_reported_not_guessed(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    loaded = load_recipe(str(baked(tmp_path, sources)))

    message = recipe_message(loaded)

    assert "Not found: 'base.safetensors', 'style.safetensors', 'face.safetensors'" in message
    assert "by name" not in message


def test_found_files_are_a_name_match_and_the_message_says_the_hashes_are_compared(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    folder = sources[0].parent
    loaded = load_recipe(str(baked(tmp_path, sources)), (folder,))
    unhashed = load_recipe(
        str(baked(tmp_path, sources, name="n.safetensors", hash_sources=False)), (folder,)
    )

    assert "compared with the recipe in the background" in recipe_message(loaded, ["More."])
    assert recipe_message(loaded, ["More."]).endswith("More.")
    assert "no hashes, so nothing proves" in recipe_message(unhashed)
    assert "2 LoRAs" in recipe_message(loaded)
    assert hash_warning(loaded.checkpoint, "0" * 64) is not None


def test_one_lora_is_said_in_the_singular(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    base, lora = make_checkpoint(folder), make_lora(folder)
    made = bake(folder, base, [entry(base, lora)], name="o.safetensors")[1]

    assert "1 LoRA," in recipe_message(load_recipe(str(made)))


def test_applying_fills_the_form_and_keeps_the_output_and_the_text_encoder_folder(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    loaded = load_recipe(str(baked(tmp_path, sources)), (sources[0].parent,))
    form = BakeForm(
        checkpoint="/old.safetensors",
        loras=(BakeLoraRow("/old-lora.safetensors"),),
        out="/keep/out.safetensors",
        te_dir="/keep/te",
        precision="bf16",
        keep_prefix=True,
    )

    applied = apply_recipe(form, loaded)

    assert applied.checkpoint == str(sources[0])
    assert applied.loras == (
        BakeLoraRow(str(sources[1]), "0.8", "global=0.5, blocks.0-3=0.25", "28"),
        BakeLoraRow(str(sources[2]), "-0.5", "", ""),
    )
    assert (applied.precision, applied.keep_prefix, applied.no_hash) == ("keep", False, False)
    assert applied.out == "/keep/out.safetensors" and applied.te_dir == "/keep/te"


def test_applying_leaves_a_missing_file_empty_but_keeps_its_options(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    applied = apply_recipe(BakeForm(checkpoint="/old"), load_recipe(str(baked(tmp_path, sources))))

    assert applied.checkpoint == ""
    assert applied.loras[0] == BakeLoraRow("", "0.8", "global=0.5, blocks.0-3=0.25", "28")


@pytest.mark.parametrize(
    ("value", "text"),
    [(1, "1"), (1.0, "1"), (0.8, "0.8"), (-0.5, "-0.5"), (1e-05, "1e-05"), (2, "2")],
)
def test_a_strength_is_written_as_typed(value: float, text: str) -> None:
    assert strength_text(value) == text
    assert float(strength_text(value)) == value


def test_a_file_without_a_recipe_says_so_in_plain_words(tmp_path: Path) -> None:
    plain = ckpt(tmp_path, "plain.safetensors")

    with pytest.raises(RecipeLoadError, match="no recipe") as error:
        load_recipe(str(plain))

    assert "Anima Merger Studio" in str(error.value)


def test_a_recipe_of_another_operation_is_not_a_bake(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    _, merged = merge(
        folder, [ckpt(folder, "a.safetensors"), ckpt(folder, "b.safetensors", seed=2)]
    )

    with pytest.raises(RecipeLoadError, match="not a bake") as error:
        load_recipe(str(merged))

    assert "Open the page that made the file" in str(error.value)


def test_a_damaged_recipe_says_what_to_do(tmp_path: Path) -> None:
    path = write_checkpoint(
        tmp_path / "x.safetensors", blocks=28, metadata={RECIPE_KEY: "{not json"}
    )

    with pytest.raises(RecipeLoadError, match="damaged"):
        load_recipe(str(path))


def test_weights_that_do_not_fit_the_checkpoint_are_refused(
    tmp_path: Path, sources: tuple[Path, Path, Path]
) -> None:
    made = baked(tmp_path, sources)
    from anima_merger.core.io import read_header

    recipe = json.loads(read_header(made).metadata[RECIPE_KEY])
    recipe["loras"][0]["weights"] = {"block_count": 28, "blocks": {"99": 1.0}}
    path = write_checkpoint(
        tmp_path / "x.safetensors", blocks=28, metadata={RECIPE_KEY: json.dumps(recipe)}
    )

    with pytest.raises(RecipeLoadError, match="LoRA 1 stored in .x.safetensors."):
        load_recipe(str(path))


@pytest.mark.parametrize("name", ["", "model.ckpt", "gone.safetensors"])
def test_a_path_that_is_not_a_model_file_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(RecipeLoadError):
        load_recipe(str(tmp_path / name) if name else "")


def test_the_loaded_type_is_immutable(tmp_path: Path, sources: tuple[Path, Path, Path]) -> None:
    loaded = load_recipe(str(baked(tmp_path, sources)))

    assert isinstance(loaded, LoadedBakeRecipe)
    with pytest.raises(AttributeError):
        loaded.precision = "x"  # type: ignore[misc]
    assert replace(loaded, precision="bf16").precision == "bf16"
