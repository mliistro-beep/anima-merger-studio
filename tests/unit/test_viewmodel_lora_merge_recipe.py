"""Loading the recipe of a merged LoRA back into the Merge LoRA form."""

import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.io import read_header
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.weights_text import parse_weights
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.lora_merge_form import LoraMergeForm
from anima_merger.viewmodel.lora_merge_recipe import (
    LoadedLoraMergeRecipe,
    apply_recipe,
    load_recipe,
    recipe_message,
)
from anima_merger.viewmodel.merge_recipe import RecipeLoadError, hash_warning
from tests.synthetic import write_checkpoint
from tests.unit.bake_helpers import bake, make_checkpoint
from tests.unit.bake_helpers import entry as bake_entry
from tests.unit.lora_merge_helpers import entry, make_lora, merge
from tests.unit.merge_helpers import ckpt
from tests.unit.merge_helpers import merge as merge_checkpoints


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return (
        make_lora(folder, "style.safetensors", seed=2),
        make_lora(folder, "face.safetensors", seed=3, blocks=40),
    )


def merged(tmp_path: Path, sources: tuple[Path, Path], **options: Any) -> Path:
    folder = tmp_path / "made"
    folder.mkdir(exist_ok=True)
    weights = parse_weights(build_profile(GENERATIONS[40]), "global=0.5, blocks.0-3=0.25")
    entries = [entry(sources[0], 0.8, weights, 28), entry(sources[1], -0.5)]
    return merge(folder, entries, **options)[1]


def test_the_recipe_of_a_merge_is_read_back(tmp_path: Path, sources: tuple[Path, Path]) -> None:
    made = merged(tmp_path, sources)

    loaded = load_recipe(str(made), (sources[0].parent,))

    assert [item.ref.path for item in loaded.loras] == list(sources)
    assert [item.strength for item in loaded.loras] == ["0.8", "-0.5"]
    assert loaded.loras[0].weights == "global=0.5, blocks.0-3=0.25"
    assert loaded.loras[1].weights == ""  # every block fully: the default is not written
    assert [item.source_blocks for item in loaded.loras] == ["28", ""]  # a guess is not kept
    assert loaded.target_blocks == 40
    assert (loaded.mode, loaded.rank, loaded.rank_method, loaded.rank_param) == (
        "concat",
        "",
        "fixed",
        "",
    )
    assert (loaded.no_te, loaded.metadata, loaded.file_format) == (False, "merged", "kohya")
    assert loaded.precision == "keep" and not loaded.no_hash
    assert [s.role for s in loaded.sources()] == ["LoRA 1", "LoRA 2"]
    assert loaded.loras[0].ref.sha256 == sha256_of_file(sources[0])


def test_the_svd_rank_and_the_rank_rule_come_back(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    fixed = load_recipe(
        str(merged(tmp_path, sources, name="f.safetensors", mode="svd", rank=8)),
        (sources[0].parent,),
    )
    rule = RankRule(RankMethod.SV_FRO, 0.95, 16)
    dynamic = load_recipe(
        str(merged(tmp_path, sources, name="d.safetensors", mode="svd", rank_rule=rule)),
        (sources[0].parent,),
    )
    ratio = load_recipe(
        str(
            merged(
                tmp_path,
                sources,
                name="r.safetensors",
                mode="svd",
                rank_rule=RankRule(RankMethod.SV_RATIO, 2, 16),
            )
        )
    )

    assert (fixed.mode, fixed.rank, fixed.rank_method, fixed.rank_param) == (
        "svd",
        "8",
        "fixed",
        "",
    )
    assert (dynamic.rank, dynamic.rank_method, dynamic.rank_param) == ("16", "sv_fro", "0.95")
    assert ratio.rank_param == "2"


def test_the_options_and_the_hashes_come_back(tmp_path: Path, sources: tuple[Path, Path]) -> None:
    loaded = load_recipe(
        str(
            merged(
                tmp_path,
                sources,
                include_text_encoder=False,
                metadata="minimal",
                file_format="peft",
                precision=None,
                hash_sources=False,
            )
        )
    )

    assert loaded.no_te and loaded.metadata == "minimal" and loaded.file_format == "peft"
    assert loaded.no_hash and loaded.loras[0].ref.sha256 is None


def test_the_files_are_looked_for_beside_the_recipe_without_other_folders(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    made = merged(tmp_path, sources)

    assert all(item.ref.path is None for item in load_recipe(str(made)).loras)
    for source in sources:
        os.link(source, made.parent / source.name)
    assert load_recipe(str(made)).loras[0].ref.path == made.parent / sources[0].name


def test_the_folders_of_the_files_already_chosen_come_first_and_links_are_skipped(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    made = merged(tmp_path, sources)
    other = tmp_path / "other"
    other.mkdir()
    (other / sources[0].name).write_bytes(b"x")
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / sources[1].name).symlink_to(sources[1])

    loaded = load_recipe(str(made), (other, linked, sources[0].parent))

    assert loaded.loras[0].ref.path == other / sources[0].name
    assert loaded.loras[1].ref.path == sources[1]


def test_a_file_that_is_gone_is_reported_not_guessed(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    message = recipe_message(load_recipe(str(merged(tmp_path, sources))))

    assert "Not found: 'style.safetensors', 'face.safetensors'" in message
    assert "by name" not in message


def test_found_files_are_a_name_match_and_the_message_says_the_hashes_are_compared(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    folder = sources[0].parent
    loaded = load_recipe(str(merged(tmp_path, sources)), (folder,))
    unhashed = load_recipe(
        str(merged(tmp_path, sources, name="n.safetensors", hash_sources=False)), (folder,)
    )

    message = recipe_message(loaded, ["More."])
    assert "compared with the recipe in the background" in message and message.endswith("More.")
    assert "2 LoRAs" in message and "for 40 blocks" in message
    assert "no hashes, so nothing proves" in recipe_message(unhashed)
    assert hash_warning(loaded.loras[0].ref, "0" * 64) is not None


def test_one_lora_is_said_in_the_singular(tmp_path: Path, sources: tuple[Path, Path]) -> None:
    made = merge(tmp_path, [entry(sources[0])], name="o.safetensors")[1]

    assert "1 LoRA," in recipe_message(load_recipe(str(made)))


def test_applying_fills_the_form_and_keeps_the_output(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    loaded = load_recipe(
        str(merged(tmp_path, sources, mode="svd", rank=8, file_format="peft", metadata="all")),
        (sources[0].parent,),
    )
    form = LoraMergeForm(
        loras=(BakeLoraRow("/old.safetensors"),),
        out="/keep/out.safetensors",
        no_te=True,
        precision="bf16",
    )

    applied = apply_recipe(form, loaded)

    assert applied.loras == (
        BakeLoraRow(str(sources[0]), "0.8", "global=0.5, blocks.0-3=0.25", "28"),
        BakeLoraRow(str(sources[1]), "-0.5", "", ""),
    )
    assert (applied.mode, applied.rank, applied.file_format, applied.metadata) == (
        "svd",
        "8",
        "peft",
        "all",
    )
    assert (applied.no_te, applied.precision, applied.no_hash) == (False, "keep", False)
    assert applied.out == "/keep/out.safetensors"


def test_applying_leaves_a_missing_file_empty_but_keeps_its_options(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    applied = apply_recipe(LoraMergeForm(), load_recipe(str(merged(tmp_path, sources))))

    assert applied.loras[0] == BakeLoraRow("", "0.8", "global=0.5, blocks.0-3=0.25", "28")


def test_a_file_without_a_recipe_says_so_in_plain_words(tmp_path: Path) -> None:
    plain = ckpt(tmp_path, "plain.safetensors")

    with pytest.raises(RecipeLoadError, match="no recipe") as error:
        load_recipe(str(plain))

    assert "Anima Merger Studio" in str(error.value)


def test_the_recipe_of_another_operation_is_not_a_lora_merge(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    _, checkpoint_merge = merge_checkpoints(
        folder, [ckpt(folder, "a.safetensors"), ckpt(folder, "b.safetensors", seed=2)]
    )
    base = make_checkpoint(folder, "base.safetensors")
    baked = bake(folder, base, [bake_entry(base, sources[0])], name="baked.safetensors")[1]

    for other in (checkpoint_merge, baked):
        with pytest.raises(RecipeLoadError, match="not a LoRA merge") as error:
            load_recipe(str(other))
        assert "Open the page that made the file" in str(error.value)


def test_the_recipe_of_a_resize_is_not_a_merge(tmp_path: Path, sources: tuple[Path, Path]) -> None:
    from anima_merger.core.lora_resize import resize_lora
    from anima_merger.core.lora_resize_request import LoraResizeRequest

    out = tmp_path / "resized.safetensors"
    resize_lora(
        LoraResizeRequest(read_header(sources[0]), RankRule(RankMethod.FIXED, None, 1)),
        out,
        protected=[],
    )

    with pytest.raises(RecipeLoadError, match="not a LoRA merge"):
        load_recipe(str(out))


def test_a_damaged_recipe_says_what_to_do(tmp_path: Path) -> None:
    path = write_checkpoint(
        tmp_path / "x.safetensors", blocks=28, metadata={RECIPE_KEY: "{not json"}
    )

    with pytest.raises(RecipeLoadError, match="damaged"):
        load_recipe(str(path))


def test_weights_that_do_not_fit_the_merge_are_refused(
    tmp_path: Path, sources: tuple[Path, Path]
) -> None:
    recipe = json.loads(read_header(merged(tmp_path, sources)).metadata[RECIPE_KEY])
    recipe["loras"][0]["weights"] = {"block_count": 40, "blocks": {"99": 1.0}}
    path = write_checkpoint(
        tmp_path / "x.safetensors", blocks=28, metadata={RECIPE_KEY: json.dumps(recipe)}
    )

    with pytest.raises(RecipeLoadError, match="LoRA 1 stored in .x.safetensors."):
        load_recipe(str(path))


@pytest.mark.parametrize("name", ["", "model.ckpt", "gone.safetensors"])
def test_a_path_that_is_not_a_model_file_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(RecipeLoadError):
        load_recipe(str(tmp_path / name) if name else "")


def test_the_loaded_type_is_immutable(tmp_path: Path, sources: tuple[Path, Path]) -> None:
    loaded = load_recipe(str(merged(tmp_path, sources)))

    assert isinstance(loaded, LoadedLoraMergeRecipe)
    with pytest.raises(AttributeError):
        loaded.precision = "x"  # type: ignore[misc]
    assert replace(loaded, precision="bf16").precision == "bf16"
