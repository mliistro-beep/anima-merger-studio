"""The rules of a temporary merge on the Preview page: the axes of the grid, the LoRAs compared
with its model A, and the modes that do not take one."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.weights_names import MAX_WEIGHT
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.preview_blocks_form import BlocksForm, blocks_options
from anima_merger.viewmodel.preview_explore_form import ExploreForm
from anima_merger.viewmodel.preview_explore_validation import validate_explore
from anima_merger.viewmodel.preview_form import (
    InvalidPreviewForm,
    PreviewForm,
    base_options,
    generate_args,
    refuse_merge,
)
from anima_merger.viewmodel.preview_grid_form import (
    GridAxisRow,
    GridForm,
    axis_options,
    grid_args,
    merge_notes,
)
from anima_merger.viewmodel.preview_grid_memory import grid_from_text, grid_to_text
from anima_merger.viewmodel.preview_merge import TemporaryMerge, temporary_merge
from anima_merger.viewmodel.preview_validation import validate_form
from tests.unit.bake_helpers import make_checkpoint

TWO = ("/m/a.safetensors", "/m/b.safetensors")
THREE = (*TWO, "/m/c.safetensors")


def merge_of(*models: str, **values: object) -> TemporaryMerge:
    roles = dict(zip(("model_a", "model_b", "model_c"), models, strict=False))
    return temporary_merge(MergeForm(**roles, **values))  # type: ignore[arg-type]


def base_with(merge: TemporaryMerge) -> PreviewForm:
    return PreviewForm(prompt="1girl", merge=merge)


def x_axis(name: str, values: str) -> GridForm:
    return GridForm(GridAxisRow(name, values))


PRESET = merge_of(*TWO, preset="flat")
AUTOMATIC = merge_of(*TWO, method="cosine_a")  # a method that sets its own weights


# -- the method axis -----------------------------------------------------------------------------


def test_a_method_for_three_models_is_refused_with_two_in_the_words_of_the_page() -> None:
    with pytest.raises(InvalidPreviewForm, match="from 3 to 3 models") as raised:
        axis_options(base_with(PRESET), x_axis("method", "weighted_sum,add_difference"))

    assert raised.value.field == "axis-x" and "Merge page" in str(raised.value)


def test_a_method_for_two_models_is_refused_with_three() -> None:
    merge = merge_of(*THREE, method="add_difference", preset="flat")

    with pytest.raises(InvalidPreviewForm, match="from 2 to 2 models"):
        axis_options(base_with(merge), x_axis("method", "add_difference,slerp"))


def test_a_method_that_needs_weights_is_refused_when_the_merge_gives_none() -> None:
    with pytest.raises(InvalidPreviewForm, match="needs weights") as raised:
        axis_options(base_with(AUTOMATIC), x_axis("method", "cosine_a,weighted_sum"))

    assert "weight or preset axis" in str(raised.value)


def test_a_weight_or_preset_axis_gives_the_weights_a_method_axis_needs() -> None:
    form = GridForm(GridAxisRow("method", "cosine_a,slerp"), GridAxisRow("weight", "0.3,0.7"))

    assert axis_options(base_with(AUTOMATIC), form)[0] == ("--x", "method=cosine_a,slerp")


def test_a_method_axis_of_automatic_methods_needs_no_weights() -> None:
    options = axis_options(base_with(AUTOMATIC), x_axis("method", "cosine_a,cosine_b"))

    assert options == [("--x", "method=cosine_a,cosine_b")]


# -- the weight and preset axes ------------------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        {"preset": "ramp_up", "low": "0.2", "high": "0.5"},
        {"source": WeightsSource.MANUAL, "weights_text": "global=0.5"},
        {"source": WeightsSource.RANDOM, "seed": "7", "high": "0.5"},
    ],
)
def test_a_weight_axis_takes_the_place_of_the_weights_of_the_merge_page(
    values: dict[str, object],
) -> None:
    base = base_with(merge_of(*TWO, **values))
    grid = x_axis("weight", "0.3,0.5,0.7")

    args = grid_args(base, grid, None)

    assert "--x=weight=0.3,0.5,0.7" in args and "--method=weighted_sum" in args
    dropped = ("--weights", "--preset", "--random-seed", "--low", "--high")
    assert not any(arg.startswith(dropped) for arg in args)
    (note,) = merge_notes(base.merge, grid)
    assert "weight axis" in note and "not used" in note


def test_the_weights_of_the_merge_page_stay_with_another_axis() -> None:
    grid = x_axis("seed", "1,2")

    assert "--preset=flat" in grid_args(base_with(PRESET), grid, None)
    assert merge_notes(PRESET, grid) == ()
    assert merge_notes(None, x_axis("weight", "1")) == ()
    assert merge_notes(AUTOMATIC, x_axis("weight", "1")) == ()


def test_the_weight_and_preset_axes_cannot_go_together() -> None:
    grid = GridForm(GridAxisRow("weight", "0.3,0.7"), GridAxisRow("preset", "flat,ramp_up"))

    with pytest.raises(InvalidPreviewForm, match="weight axis or the preset axis") as raised:
        axis_options(base_with(PRESET), grid)

    assert raised.value.field == "axis-y"


# -- the lower value a flat preset does not use --------------------------------------------------


FLAT_LOW = merge_of(*TWO, preset="flat", low="0.2", high="0.6")


def test_a_preset_axis_keeps_the_lower_value_the_flat_preset_did_not_use() -> None:
    grid = x_axis("preset", "flat,ramp_up")

    args = grid_args(base_with(FLAT_LOW), grid, None)

    assert "--preset=ramp_up" in args and "--low=0.2" in args and "--high=0.6" in args
    (note,) = merge_notes(FLAT_LOW, grid)
    assert "0.2" in note
    assert "--low=0.2" not in generate_args(base_with(FLAT_LOW))


def test_a_preset_axis_of_flat_presets_needs_no_lower_value() -> None:
    grid = x_axis("preset", "flat")

    assert "--low=0.2" not in grid_args(base_with(FLAT_LOW), grid, None)
    assert merge_notes(FLAT_LOW, grid) == ()


@pytest.mark.parametrize(("low", "high"), [("0.8", "0.6"), ("1.5", ""), ("-999", "0.6")])
def test_a_lower_value_the_presets_cannot_take_is_refused_before_the_job(
    low: str, high: str
) -> None:
    merge = merge_of(*TWO, preset="flat", low=low, high=high)

    with pytest.raises(InvalidPreviewForm, match="lower value") as raised:
        axis_options(base_with(merge), x_axis("preset", "flat,ramp_up"))

    assert raised.value.field == "axis-x"
    assert axis_options(base_with(merge), x_axis("preset", "flat"))


def test_a_lower_value_that_is_not_a_number_is_left_out() -> None:
    assert merge_of(*TWO, preset="flat", low="abc").unused_low is None


# -- an axis left from the other source ----------------------------------------------------------


def test_a_checkpoint_axis_with_a_merge_is_refused_in_the_words_of_the_page() -> None:
    grid = GridForm(GridAxisRow("seed", "1,2"), GridAxisRow("model", "", TWO))

    with pytest.raises(InvalidPreviewForm, match="Use a checkpoint") as raised:
        axis_options(base_with(PRESET), grid)

    assert raised.value.field == "axis-y" and "--" not in str(raised.value)


@pytest.mark.parametrize(
    ("name", "values"), [("weight", "0.3,0.5"), ("method", "slerp"), ("preset", "flat")]
)
def test_an_axis_of_a_merge_without_a_merge_is_refused_in_the_words_of_the_page(
    name: str, values: str
) -> None:
    base = PreviewForm(prompt="1girl", checkpoint="/m/c.safetensors")

    with pytest.raises(InvalidPreviewForm, match="Try in the Preview") as raised:
        axis_options(base, x_axis(name, values))

    assert raised.value.field == "axis-x" and "--" not in str(raised.value)


def test_a_weight_axis_goes_with_an_automatic_method() -> None:
    assert axis_options(base_with(AUTOMATIC), x_axis("weight", "0.3,0.7")) == [
        ("--x", "weight=0.3,0.7")
    ]


@pytest.mark.parametrize(
    ("values", "given"),
    [
        (
            {"source": WeightsSource.MANUAL, "weights_text": "global=0.5"},
            "written on the Merge page",
        ),
        ({"source": WeightsSource.RANDOM, "seed": "7"}, "random weights"),
    ],
)
def test_a_preset_axis_replaces_only_a_preset(values: dict[str, object], given: str) -> None:
    merge = merge_of(*TWO, **values)

    with pytest.raises(InvalidPreviewForm, match=given) as raised:
        axis_options(base_with(merge), x_axis("preset", "flat,ramp_up"))

    assert "Try in the Preview" in str(raised.value)
    assert axis_options(base_with(PRESET), x_axis("preset", "flat,ramp_up"))


def test_the_weight_axis_takes_the_limit_of_the_weights() -> None:
    top = f"{MAX_WEIGHT:g}"

    assert axis_options(base_with(AUTOMATIC), x_axis("weight", f"-{top},{top}"))
    with pytest.raises(InvalidPreviewForm, match=f"-{top} to {top}"):
        axis_options(base_with(AUTOMATIC), x_axis("weight", f"0,{MAX_WEIGHT + 0.5}"))


# -- the LoRAs and model A -----------------------------------------------------------------------


def test_the_merge_keeps_the_block_count_of_its_model_a() -> None:
    form = MergeForm(model_a=TWO[0], model_b=TWO[1], preset="flat")

    assert temporary_merge(form).block_count is None
    assert temporary_merge(form, 40).block_count == 40


def test_a_lora_for_more_blocks_than_model_a_of_the_merge_is_refused(tmp_path: Path) -> None:
    a = make_checkpoint(tmp_path, "a.safetensors")
    b = make_checkpoint(tmp_path, "b.safetensors")
    lora = BakeLoraRow(str(make_checkpoint(tmp_path, "lora.safetensors")))
    merge = temporary_merge(MergeForm(model_a=str(a), model_b=str(b), preset="flat"), 28)
    form = PreviewForm(prompt="1girl", loras=(lora,), merge=merge)

    problems = validate_form(form, None, (40,))

    assert [p.field for p in problems] == ["lora-0"]
    assert "temporary merge has 28" in problems[0].text
    assert validate_form(form, None, (28,)) == ()
    assert validate_form(replace(form, merge=replace(merge, block_count=None)), None, (40,)) == ()


# -- the modes that do not take a merge ----------------------------------------------------------


def test_refuse_merge_names_the_checkpoint_field_and_lets_a_checkpoint_pass() -> None:
    with pytest.raises(InvalidPreviewForm, match="one checkpoint") as raised:
        refuse_merge(base_with(PRESET))

    assert raised.value.field == "checkpoint"
    refuse_merge(PreviewForm(checkpoint="/m/c.safetensors"))
    with pytest.raises(InvalidPreviewForm, match="one checkpoint"):
        base_options(replace(base_with(PRESET), checkpoint="/m/c.safetensors"))


def test_the_blocks_options_refuse_a_merge_before_the_lora() -> None:
    with pytest.raises(InvalidPreviewForm, match="one checkpoint"):
        blocks_options(base_with(PRESET), BlocksForm())


def test_explore_ignores_the_temporary_merge_of_the_page(tmp_path: Path) -> None:
    models = tuple(str(make_checkpoint(tmp_path, n)) for n in ("a.safetensors", "b.safetensors"))
    gone = temporary_merge(
        MergeForm(model_a=str(tmp_path / "gone.safetensors"), model_b=models[1], preset="flat")
    )

    problems = validate_explore(base_with(gone), ExploreForm(models=models), ())

    assert problems == ()


# -- the grid memory -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["weight", "method", "preset"])
def test_the_axes_of_a_merge_are_not_brought_back(name: str) -> None:
    text = grid_to_text(GridForm(GridAxisRow("seed", "1,2"), GridAxisRow(name, "flat,slerp")))

    form = grid_from_text(text)

    assert form.x == GridAxisRow("seed", "1,2") and form.y == GridAxisRow()
