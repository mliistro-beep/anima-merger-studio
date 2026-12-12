"""The Preview page with a temporary merge in the place of its checkpoint."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.preview_blocks_form import BlocksForm, blocks_options
from anima_merger.viewmodel.preview_form import (
    InvalidPreviewForm,
    PreviewForm,
    generate_args,
    generate_job,
    model_stem,
)
from anima_merger.viewmodel.preview_grid_form import (
    GridAxisRow,
    GridForm,
    axis_names,
    axis_options,
    grid_args,
)
from anima_merger.viewmodel.preview_memory import form_from_text, form_to_text
from anima_merger.viewmodel.preview_merge import temporary_merge
from anima_merger.viewmodel.preview_validation import validate_form
from tests.unit.bake_helpers import make_checkpoint

TWO = ("/m/a.safetensors", "/m/b.safetensors")
MERGE = temporary_merge(MergeForm(model_a=TWO[0], model_b=TWO[1], preset="ramp_up"))
BASE = PreviewForm(checkpoint="/m/ignored.safetensors", prompt="1girl", merge=MERGE)


def test_generate_gets_the_merge_instead_of_the_checkpoint() -> None:
    args = generate_args(BASE)

    assert not any(arg.startswith("--model") for arg in args)
    merge = args.index("--merge")
    assert args[merge + 1 : merge + 3] == TWO and "--preset=ramp_up" in args
    assert "a.safetensors + b.safetensors" in generate_job(BASE).label
    assert model_stem(BASE) == "merge_a" and model_stem(replace(BASE, merge=None)) == "ignored"


def test_a_grid_offers_the_axes_of_the_merge_and_no_model_axis() -> None:
    names = axis_names(0, advanced=True, merging=True)

    assert {"weight", "method", "preset"} <= set(names) and "model" not in names
    assert "weight" not in axis_names(0, advanced=False, merging=True)


def test_the_axes_of_the_merge_are_checked_and_sent(tmp_path: Path) -> None:
    form = GridForm(GridAxisRow("method", "weighted_sum,slerp"))

    assert axis_options(BASE, form) == [("--x", "method=weighted_sum,slerp")]
    args = grid_args(BASE, GridForm(GridAxisRow("preset", "flat,ramp_up")), tmp_path / "g")
    assert "--merge" in args and "--x=preset=flat,ramp_up" in args
    with pytest.raises(InvalidPreviewForm, match="magic"):
        axis_options(BASE, GridForm(GridAxisRow("method", "magic")))
    with pytest.raises(InvalidPreviewForm, match="nope"):
        axis_options(BASE, GridForm(GridAxisRow("preset", "nope")))
    with pytest.raises(InvalidPreviewForm, match="-10"):
        axis_options(BASE, GridForm(GridAxisRow("weight", "0.3,11")))


def test_a_weight_axis_replaces_the_weights_of_the_merge() -> None:
    manual = temporary_merge(
        MergeForm(
            model_a=TWO[0],
            model_b=TWO[1],
            source=WeightsSource.MANUAL,
            weights_text="global=0.5",
        )
    )

    options = axis_options(replace(BASE, merge=manual), GridForm(GridAxisRow("weight", "0.3,0.7")))

    assert options == [("--x", "weight=0.3,0.7")]


def test_the_blocks_mode_refuses_a_merge() -> None:
    base = replace(BASE, loras=(BakeLoraRow("/l/a.safetensors"),))

    with pytest.raises(InvalidPreviewForm, match="one checkpoint") as raised:
        blocks_options(base, BlocksForm())

    assert raised.value.field == "checkpoint"


def test_with_a_merge_the_checkpoint_is_not_asked_and_its_models_are_checked(
    tmp_path: Path,
) -> None:
    a = make_checkpoint(tmp_path, "a.safetensors")
    merge = temporary_merge(
        MergeForm(model_a=str(a), model_b=str(tmp_path / "gone.safetensors"), preset="flat")
    )

    problems = validate_form(PreviewForm(prompt="x", merge=merge), None, ())

    assert [p.field for p in problems] == ["merge"]
    assert "gone.safetensors" in problems[0].text


def test_the_merge_is_not_remembered() -> None:
    assert form_from_text(form_to_text(BASE)).merge is None
