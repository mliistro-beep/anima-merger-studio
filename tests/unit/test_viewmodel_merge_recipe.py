"""Loading the recipe of a merged file back into the Merge form."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.hashing import sha256_of_file
from anima_merger.core.precision import Precision
from anima_merger.core.recipe import RECIPE_KEY
from anima_merger.core.weights_text import format_weights
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.merge_recipe import (
    RecipeLoadError,
    apply_recipe,
    block_count_warning,
    hash_failed_text,
    hash_warning,
    load_recipe,
    recipe_message,
    recipe_report,
)
from tests.synthetic import PREFIX_AESTHETIC, write_checkpoint
from tests.unit.bake_helpers import bake, default_weights, entry, make_checkpoint, make_lora
from tests.unit.merge_helpers import ckpt, merge, weights_for
from tests.unit.recipe_helpers import recipe_data


@pytest.fixture
def sources(tmp_path: Path) -> list[Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return [ckpt(folder, f"{name}.safetensors", seed=i) for i, name in enumerate("abc", 1)]


@pytest.fixture
def merged(tmp_path: Path, sources: list[Path]) -> Path:
    folder = tmp_path / "made"
    folder.mkdir()
    _, out = merge(folder, sources[:2], glob=0.25)
    return out


def test_the_recipe_of_a_merge_is_read_back(merged: Path, sources: list[Path]) -> None:
    loaded = load_recipe(str(merged), (sources[0].parent,))

    assert loaded.method == "weighted_sum"
    assert loaded.weights_text == "global=0.25"
    assert loaded.precision == "keep" and loaded.new_blocks == "keep_a"
    assert not loaded.keep_prefix and not loaded.no_hash
    assert loaded.seed is None and loaded.block_count == 28
    assert [s.path for s in loaded.sources] == sources[:2]
    assert [s.role for s in loaded.sources] == ["A", "B"]


def test_the_weights_text_is_the_one_the_core_writes(tmp_path: Path, sources: list[Path]) -> None:
    folder = tmp_path / "made"
    folder.mkdir()
    weights = weights_for(sources[0], 0.5).with_block(3, 0.1)
    _, out = merge(folder, sources[:2], weights=weights)

    loaded = load_recipe(str(out), (sources[0].parent,))

    assert loaded.weights_text == format_weights(weights)


def test_the_sources_are_looked_for_beside_the_file_when_no_folder_is_given(
    tmp_path: Path, sources: list[Path]
) -> None:
    _, out = merge(sources[0].parent, sources[:2], name="out.safetensors")

    loaded = load_recipe(str(out))

    assert [s.path for s in loaded.sources] == sources[:2]


def test_the_folders_of_the_models_already_chosen_come_before_the_folder_of_the_recipe(
    tmp_path: Path, sources: list[Path]
) -> None:
    mine = tmp_path / "mine"
    mine.mkdir()
    chosen = mine / sources[0].name
    shutil.copy(sources[0], chosen)
    _, out = merge(sources[0].parent, sources[:2], name="out.safetensors")

    loaded = load_recipe(str(out), (mine,))

    assert [s.path for s in loaded.sources] == [chosen, sources[1]]  # B only beside the recipe


def test_a_source_that_is_a_link_is_not_taken(tmp_path: Path, sources: list[Path]) -> None:
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / sources[0].name).symlink_to(sources[0])
    _, out = merge(tmp_path, sources[:2], name="out.safetensors")

    loaded = load_recipe(str(out), (linked,))

    assert loaded.sources[0].path is None  # not in the linked folder; the real file is elsewhere
    assert loaded.sources[1].path is None


def test_a_folder_that_cannot_be_looked_into_is_skipped(
    tmp_path: Path, sources: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    real = Path.is_file

    def refuse(self: Path, **kwargs: object) -> bool:
        if self.parent == locked:
            raise PermissionError(13, "Permission denied")
        return real(self, **kwargs)

    monkeypatch.setattr(Path, "is_file", refuse)
    _, out = merge(sources[0].parent, sources[:2], name="out.safetensors")

    loaded = load_recipe(str(out), (locked,))

    assert [s.path for s in loaded.sources] == sources[:2]


def test_the_recipe_hash_and_block_count_of_each_source_are_kept(
    merged: Path, sources: list[Path]
) -> None:
    loaded = load_recipe(str(merged), (sources[0].parent,))

    assert [s.block_count for s in loaded.sources] == [28, 28]
    assert [s.sha256 for s in loaded.sources] == [sha256_of_file(p) for p in sources[:2]]


def test_the_options_come_back(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    a = ckpt(folder, "a.safetensors", prefix=PREFIX_AESTHETIC)
    b = ckpt(folder, "b.safetensors", seed=2)
    _, out = merge(
        folder,
        [a, b],
        name="o.safetensors",
        precision=Precision.BF16,
        output_prefix=None,
        new_blocks="from_source",
        seed=5,
        hash_sources=False,
    )

    loaded = load_recipe(str(out))

    assert loaded.precision == "bf16" and loaded.new_blocks == "from_source"
    assert loaded.keep_prefix and loaded.no_hash and loaded.seed == 5


def test_a_source_that_is_gone_is_reported_not_guessed(
    merged: Path, sources: list[Path], tmp_path: Path
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    shutil.move(sources[1], other / sources[1].name)

    loaded = load_recipe(str(merged), (sources[0].parent,))

    assert [s.path for s in loaded.sources] == [sources[0], None]
    message = recipe_message(loaded)
    assert "b.safetensors" in message and "Not found" in message
    assert "a.safetensors" not in message.split("Not found")[1]


def test_a_found_source_is_a_name_match_and_the_message_says_the_hashes_are_compared(
    merged: Path, sources: list[Path]
) -> None:
    message = recipe_message(load_recipe(str(merged), (sources[0].parent,)))

    assert "by name" in message and "compared" in message
    assert "Not found" not in message


def test_a_recipe_without_hashes_says_nothing_proves_the_files_are_the_same(
    tmp_path: Path, sources: list[Path]
) -> None:
    folder = tmp_path / "made"
    folder.mkdir()
    _, out = merge(folder, sources[:2], hash_sources=False)

    message = recipe_message(load_recipe(str(out), (sources[0].parent,)))

    assert "by name" in message and "no hashes" in message


def test_the_extra_lines_are_added_to_the_message(merged: Path, sources: list[Path]) -> None:
    loaded = load_recipe(str(merged), (sources[0].parent,))

    message = recipe_message(loaded, ("Check this.", "And this."))

    assert message.endswith("Check this. And this.")


def test_the_same_hash_gives_no_warning_and_another_one_does(
    merged: Path, sources: list[Path]
) -> None:
    ref = load_recipe(str(merged), (sources[0].parent,)).sources[0]

    assert hash_warning(ref, sha256_of_file(sources[0])) is None
    assert hash_warning(ref, sha256_of_file(sources[0]).upper()) is None
    text = hash_warning(ref, sha256_of_file(sources[1]))
    assert text is not None and "same name, different file" in text
    assert "a.safetensors" in text and "recipe" in text
    assert hash_warning(replace(ref, sha256=None), "0" * 64) is None


def test_a_hash_that_could_not_be_computed_is_said(merged: Path, sources: list[Path]) -> None:
    ref = load_recipe(str(merged), (sources[0].parent,)).sources[0]

    text = hash_failed_text(ref, OSError(5, "Input/output error"))

    assert "a.safetensors" in text and "Input/output error" in text
    assert "not proved" in text
    assert "not proved" in hash_failed_text(ref, RuntimeError("boom"))
    assert "could not be computed, so" in hash_failed_text(ref, RuntimeError())  # no detail


def test_another_block_count_than_the_recipe_is_warned(merged: Path, sources: list[Path]) -> None:
    ref = load_recipe(str(merged), (sources[0].parent,)).sources[0]

    assert block_count_warning(ref, 28) is None
    text = block_count_warning(ref, 40)
    assert text is not None and "40" in text and "28" in text and "a.safetensors" in text
    assert "weights" in text
    assert block_count_warning(replace(ref, block_count=None), 40) is None


def test_the_message_names_the_seed_and_says_it_is_not_used_unless_random_weights(
    tmp_path: Path, sources: list[Path]
) -> None:
    folder = tmp_path / "made"
    folder.mkdir()
    _, out = merge(folder, sources[:2], seed=9)

    message = recipe_message(load_recipe(str(out), (sources[0].parent,)))

    assert "seed 9" in message and "weighted_sum" in message
    assert "not used unless you choose random weights" in message
    assert "bounds" in message  # the lower and upper values are not stored in recipes


def test_more_models_than_the_page_holds_are_said(tmp_path: Path) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    paths = [ckpt(folder, f"{n}.safetensors", seed=i) for i, n in enumerate("abcd", 1)]
    _, out = merge(folder, paths, name="o.safetensors", method="model_stock", glob=1.0)

    loaded = load_recipe(str(out))

    assert len(loaded.sources) == 4
    assert "holds 3" in recipe_message(loaded)
    form = apply_recipe(MergeForm(), loaded)
    assert (form.model_a, form.model_b, form.model_c) == tuple(str(p) for p in paths[:3])


def test_applying_fills_the_form_and_keeps_the_output(
    merged: Path, sources: list[Path], tmp_path: Path
) -> None:
    loaded = load_recipe(str(merged), (sources[0].parent,))
    before = MergeForm(
        model_c="/old/c.safetensors",
        out=str(tmp_path / "mine.safetensors"),
        preset="ramp_up",
        low="0.2",
        high="0.4",
        seed="3",
    )

    form = apply_recipe(before, loaded)

    assert form.model_a == str(sources[0]) and form.model_b == str(sources[1])
    assert form.model_c == ""
    assert form.method == "weighted_sum" and form.source is WeightsSource.MANUAL
    assert form.weights_text == "global=0.25"
    assert (form.preset, form.low, form.high) == ("", "", "")
    assert form.out == before.out
    assert form.seed == ""


def test_applying_puts_the_seed_in_its_field_and_a_missing_source_empty(
    tmp_path: Path, sources: list[Path]
) -> None:
    folder = tmp_path / "made"
    folder.mkdir()
    _, out = merge(folder, sources[:2], seed=9)
    loaded = load_recipe(str(out), (sources[0].parent,))
    loaded = replace(loaded, sources=(loaded.sources[0], replace(loaded.sources[1], path=None)))

    form = apply_recipe(MergeForm(model_b="/stale.safetensors"), loaded)

    assert form.seed == "9" and form.model_b == ""


def test_a_file_without_a_recipe_says_so_in_plain_words(tmp_path: Path) -> None:
    plain = ckpt(tmp_path, "plain.safetensors")

    with pytest.raises(RecipeLoadError, match="no recipe") as error:
        load_recipe(str(plain))

    assert "Anima Merger Studio" in str(error.value)
    assert "no recipe" in recipe_report(str(plain))


def test_a_recipe_of_another_operation_is_not_a_merge(tmp_path: Path) -> None:
    base_model = make_checkpoint(tmp_path, "base.safetensors")
    lora = make_lora(tmp_path, "style.safetensors")
    _, path = bake(
        tmp_path, base_model, [entry(base_model, lora, 0.5, default_weights(base_model))]
    )

    with pytest.raises(RecipeLoadError, match="not a checkpoint merge"):
        load_recipe(str(path))


def test_a_damaged_recipe_says_what_to_do(tmp_path: Path) -> None:
    path = write_checkpoint(
        tmp_path / "x.safetensors", blocks=28, metadata={RECIPE_KEY: "{not json"}
    )

    with pytest.raises(RecipeLoadError, match="damaged") as error:
        load_recipe(str(path))
    with pytest.raises(RecipeLoadError, match="damaged"):
        recipe_report(str(path))

    assert "not valid JSON" in str(error.value)


def test_weights_that_do_not_fit_the_layout_are_refused(tmp_path: Path) -> None:
    data = recipe_data(weights={"block_count": 28, "blocks": {"99": 1.0}})
    path = write_checkpoint(
        tmp_path / "x.safetensors", blocks=28, metadata={RECIPE_KEY: json.dumps(data)}
    )

    with pytest.raises(RecipeLoadError, match="weights"):
        load_recipe(str(path))


@pytest.mark.parametrize("name", ["", "model.ckpt", "gone.safetensors"])
def test_a_path_that_is_not_a_model_file_is_refused(tmp_path: Path, name: str) -> None:
    text = str(tmp_path / name) if name else ""

    with pytest.raises(RecipeLoadError):
        load_recipe(text)


def test_a_file_that_is_not_safetensors_inside_is_refused(tmp_path: Path) -> None:
    bad = tmp_path / "bad.safetensors"
    bad.write_bytes(b"not a model at all")

    with pytest.raises(RecipeLoadError, match="read"):
        load_recipe(str(bad))


def test_the_report_is_what_the_recipe_command_prints(merged: Path) -> None:
    report = recipe_report(str(merged))

    assert report.startswith("Recipe of ")
    assert "Method: weighted_sum" in report


def test_the_profile_of_the_loaded_weights_is_the_one_of_a(merged: Path) -> None:
    loaded = load_recipe(str(merged))

    assert build_profile(GENERATIONS[loaded.block_count]).block_count == 28


def test_a_file_that_cannot_be_opened_says_what_to_check(
    merged: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: Path) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("anima_merger.viewmodel.merge_recipe.read_header", refuse)

    with pytest.raises(RecipeLoadError, match="Permission denied"):
        load_recipe(str(merged))


def test_when_no_source_is_found_the_message_does_not_claim_a_name_match(
    merged: Path,
) -> None:
    message = recipe_message(load_recipe(str(merged)))

    assert "Not found: 'a.safetensors', 'b.safetensors'" in message
    assert "by name" not in message
