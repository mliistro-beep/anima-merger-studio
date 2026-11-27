"""The Explore mode of the Preview page: its merge, its tries and the `explore` job."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.preview.explore_seeds import weight_seeds
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.preview_explore_form import (
    ExploreForm,
    cell_weight_seeds,
    explore_args,
    explore_cell_count,
    explore_job,
    explore_options,
    explore_stem,
    merge_form_for,
    replaces_merge_choices,
    with_explore_seed,
)
from anima_merger.viewmodel.preview_form import InvalidPreviewForm, PreviewForm

BASE = PreviewForm(checkpoint="/m/ignored.safetensors", prompt="1girl")
TWO = ("/m/a.safetensors", "/m/b.safetensors")


def test_the_defaults_and_the_merge_are_written_as_explore_reads_them(tmp_path: Path) -> None:
    form = ExploreForm(models=TWO, explore_seed="77")

    args = explore_args(BASE, form, tmp_path / "e")

    assert args[0] == "explore" and "--model" not in " ".join(args)
    assert "--method=weighted_sum" in args and "--count=8" in args
    assert "--explore-seed=77" in args and "--prompt=1girl" in args
    merge = args.index("--merge")
    assert args[merge + 1 : merge + 3] == TWO
    assert f"--out={tmp_path / 'e'}" in args
    assert explore_cell_count(form) == 8


def test_bounds_count_and_new_blocks_are_given_when_chosen() -> None:
    form = ExploreForm(
        models=TWO, low="0.2", high="0.8", count="12", new_blocks="from_source", explore_seed="1"
    )

    options = explore_options(form)

    assert ("--low", "0.2") in options and ("--high", "0.8") in options
    assert ("--count", "12") in options and ("--new-blocks", "from_source") in options


def test_a_check_has_no_folder_and_may_have_no_explore_seed() -> None:
    args = explore_args(BASE, ExploreForm(models=TWO), None, check=True)

    assert "--check" in args and not any(a.startswith(("--out", "--explore-seed")) for a in args)
    assert "a.safetensors" in explore_job(BASE, ExploreForm(models=TWO), None, check=True).label


@pytest.mark.parametrize(
    ("form", "field", "words"),
    [
        (ExploreForm(models=("/m/a.safetensors",)), "explore-models", "2"),
        (ExploreForm(models=(*TWO, "/m/c.safetensors", "/m/d.safetensors")), "explore-models", "3"),
        (ExploreForm(models=TWO, method="add_difference"), "explore-models", "3"),
        (ExploreForm(models=(*TWO, "/m/c.safetensors")), "explore-models", "weighted_sum"),
        (ExploreForm(models=TWO, method="magic"), "explore-method", "magic"),
        (ExploreForm(models=TWO, low="x"), "explore-low", "-10"),
        (ExploreForm(models=TWO, high="11"), "explore-high", "10"),
        (ExploreForm(models=TWO, low="0.9", high="0.1"), "explore-low", "above"),
        (ExploreForm(models=TWO, count="0"), "explore-count", "100"),
        (ExploreForm(models=TWO, count="101"), "explore-count", "100"),
        (ExploreForm(models=TWO, explore_seed="-1"), "explore-seed", "whole number"),
        (ExploreForm(models=TWO, new_blocks="odd"), "explore-new-blocks", "keep_a"),
        (ExploreForm(models=("/m/a.ckpt", "/m/b.safetensors")), "explore-models", ".safetensors"),
    ],
)
def test_a_wrong_choice_says_what_to_do(form: ExploreForm, field: str, words: str) -> None:
    with pytest.raises(InvalidPreviewForm, match=words) as raised:
        explore_options(form)

    assert raised.value.field == field


def test_an_empty_explore_seed_gets_a_new_one_and_a_given_one_stays() -> None:
    assert with_explore_seed(ExploreForm(), choose=lambda: 1234).explore_seed == "1234"
    assert with_explore_seed(ExploreForm(explore_seed="5"), choose=lambda: 1).explore_seed == "5"


def test_the_weight_seeds_of_the_cells_are_those_of_explore() -> None:
    form = ExploreForm(models=TWO, count="3", explore_seed="9")

    assert cell_weight_seeds(form) == weight_seeds(9, 3)
    assert cell_weight_seeds(ExploreForm(models=TWO)) == ()


def test_the_folder_is_named_after_the_merge() -> None:
    assert explore_stem(ExploreForm(models=TWO)) == "merge_a"
    assert explore_cell_count(ExploreForm(count="x")) is None


def test_the_merge_page_gets_the_merge_of_a_cell_and_keeps_its_other_choices() -> None:
    current = MergeForm(model_a="/old.safetensors", precision="bf16", out="/o/m.safetensors")
    form = ExploreForm(
        models=(*TWO, "/m/c.safetensors"),
        method="add_difference",
        low="0.2",
        high="0.8",
        new_blocks="from_source",
    )

    merged = merge_form_for(current, form, 4242)

    assert (merged.model_a, merged.model_b, merged.model_c) == (*TWO, "/m/c.safetensors")
    assert merged.method == "add_difference" and merged.source is WeightsSource.RANDOM
    assert (merged.seed, merged.low, merged.high) == ("4242", "0.2", "0.8")
    assert merged.new_blocks == "from_source"
    assert (merged.precision, merged.out) == ("bf16", "/o/m.safetensors")


def test_the_label_of_a_run_names_the_merge(tmp_path: Path) -> None:
    job = explore_job(BASE, ExploreForm(models=TWO, explore_seed="1"), tmp_path / "e")

    assert job.label.startswith("Exploration of a.safetensors + b.safetensors")


def test_the_same_checkpoint_twice_is_refused() -> None:
    form = ExploreForm(models=("/m/a.safetensors", "/m/x/../a.safetensors"))

    with pytest.raises(InvalidPreviewForm, match="twice") as raised:
        explore_options(form)

    assert raised.value.field == "explore-models"


def test_the_bounds_are_passed_as_they_were_typed() -> None:
    form = ExploreForm(models=TWO, low="0.00001", high="0.1234567", explore_seed="1")

    assert ("--low", "0.00001") in explore_options(form)
    assert ("--high", "0.1234567") in explore_options(form)
    merged = merge_form_for(MergeForm(), form, 7)
    assert (merged.low, merged.high) == ("0.00001", "0.1234567")


def test_filling_the_merge_page_replaces_something_only_when_it_had_other_choices() -> None:
    form = ExploreForm(models=TWO)
    wanted = merge_form_for(MergeForm(), form, 7)

    assert not replaces_merge_choices(MergeForm(), wanted)  # an empty page
    assert not replaces_merge_choices(wanted, wanted)
    same_paths = replace(wanted, model_b="/m/x/../b.safetensors")
    assert not replaces_merge_choices(same_paths, wanted)
    swapped = replace(wanted, model_a=TWO[1], model_b=TWO[0])
    assert replaces_merge_choices(swapped, wanted)
    assert replaces_merge_choices(replace(wanted, seed="8"), wanted)
    assert replaces_merge_choices(replace(wanted, source=WeightsSource.PRESET), wanted)
