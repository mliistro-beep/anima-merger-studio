"""The Grid mode of the Preview page: its axes and the arguments of the `grid` job."""

from pathlib import Path

import pytest

from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.preview_form import InvalidPreviewForm, PreviewForm
from anima_merger.viewmodel.preview_grid_form import (
    DEFAULT_RANDOM_SEEDS,
    GridAxisRow,
    GridForm,
    axis_names,
    axis_options,
    cell_count,
    grid_args,
    grid_job,
    random_seeds,
    used_axes,
)

BASE = PreviewForm(checkpoint="/m/base.safetensors", prompt="a red dress")
ONE_LORA = PreviewForm(
    checkpoint="/m/base.safetensors",
    prompt="a red dress",
    loras=(BakeLoraRow("/l/acl.safetensors", strength="0.8"),),
)


def grid(
    x: GridAxisRow, y: GridAxisRow | None = None, *, scale_blocks: str = "", scale_lora: str = "1"
) -> GridForm:
    return GridForm(x=x, y=y or GridAxisRow(), scale_blocks=scale_blocks, scale_lora=scale_lora)


def test_the_names_offered_grow_with_the_loras_and_the_advanced_mode() -> None:
    assert axis_names(0, advanced=False) == ("seed", "steps", "cfg", "sampler", "prompt")
    assert axis_names(2, advanced=False)[-2:] == ("strength1", "strength2")
    assert axis_names(1, advanced=True)[-3:] == ("flow_shift", "model", "scale")


def test_the_axes_are_written_as_the_command_reads_them() -> None:
    form = grid(GridAxisRow("seed", "1, 2,3"), GridAxisRow("cfg", "4,6.5"))

    assert axis_options(BASE, form) == [("--x", "seed=1,2,3"), ("--y", "cfg=4,6.5")]
    assert cell_count(form) == 6


def test_a_trailing_comma_is_forgiven_and_spaces_around_values_are_dropped() -> None:
    form = grid(GridAxisRow("prompt", "red , blue, "))

    assert axis_options(BASE, form) == [("--x", "prompt=red,blue")]


def test_the_model_axis_takes_the_chosen_files_as_absolute_paths() -> None:
    form = grid(GridAxisRow("model", models=("a.safetensors", "/m/b.safetensors")))

    (option,) = axis_options(BASE, form)
    assert option == ("--x", f"model={Path.cwd() / 'a.safetensors'},/m/b.safetensors")


def test_the_scale_axis_brings_its_blocks_and_its_lora() -> None:
    form = grid(GridAxisRow("scale", "0,0.5,1"), scale_blocks=" 12-15 ", scale_lora="1")

    assert axis_options(ONE_LORA, form) == [
        ("--x", "scale=0,0.5,1"),
        ("--scale-blocks", "12-15"),
        ("--scale-lora", "1"),
    ]


@pytest.mark.parametrize(
    ("form", "field", "words"),
    [
        (grid(GridAxisRow()), "axis-x", "Choose what changes"),
        (grid(GridAxisRow("seed", " , ")), "axis-x", "no values"),
        (grid(GridAxisRow("seed", "1,x")), "axis-x", "seed"),
        (grid(GridAxisRow("steps", "0")), "axis-x", "steps"),
        (grid(GridAxisRow("cfg", "4,4.0")), "axis-x", "same value"),
        (grid(GridAxisRow("sampler", "euler,dpm")), "axis-x", "dpm"),
        (grid(GridAxisRow("prompt", "blue,green")), "axis-x", "blue"),
        (grid(GridAxisRow("strength1", "0.5")), "axis-x", "LoRA 1"),
        (grid(GridAxisRow("model", models=("/m/a.ckpt",))), "axis-x", ".safetensors"),
        (grid(GridAxisRow("scale", "0,1")), "axis-x", "blocks"),
        (grid(GridAxisRow("seed", "1"), GridAxisRow("seed", "2")), "axis-y", "twice"),
        (
            GridForm(x=GridAxisRow("seed", "1"), z=GridAxisRow("cfg", "4")),
            "axis-z",
            "Y",
        ),
    ],
)
def test_a_wrong_axis_says_what_to_do(form: GridForm, field: str, words: str) -> None:
    with pytest.raises(InvalidPreviewForm, match=words) as raised:
        axis_options(BASE, form)

    assert raised.value.field == field


def test_strengths_and_scales_are_checked_against_the_loras() -> None:
    assert axis_options(ONE_LORA, grid(GridAxisRow("strength1", "0.4,1.2"))) == [
        ("--x", "strength1=0.4,1.2")
    ]
    with pytest.raises(InvalidPreviewForm, match="-10"):
        axis_options(ONE_LORA, grid(GridAxisRow("strength1", "11")))
    with pytest.raises(InvalidPreviewForm, match="LoRA 2"):
        axis_options(ONE_LORA, grid(GridAxisRow("scale", "0,1"), scale_blocks="12", scale_lora="2"))
    with pytest.raises(InvalidPreviewForm, match="12-15"):
        axis_options(ONE_LORA, grid(GridAxisRow("scale", "0,1"), scale_blocks="twelve"))


def test_scale_and_model_cannot_go_together() -> None:
    form = grid(
        GridAxisRow("scale", "0,1"),
        GridAxisRow("model", models=("/m/a.safetensors",)),
        scale_blocks="12",
    )

    with pytest.raises(InvalidPreviewForm, match="model"):
        axis_options(ONE_LORA, form)


def test_more_cells_than_the_limit_are_refused_with_the_count() -> None:
    values = ",".join(str(n) for n in range(1, 12))
    form = grid(GridAxisRow("seed", values), GridAxisRow("steps", values))

    assert cell_count(form) == 121
    with pytest.raises(InvalidPreviewForm, match=f"121.*{MAX_CELLS}"):
        axis_options(BASE, form)


def test_the_cell_count_of_axes_that_cannot_be_read_is_none() -> None:
    assert cell_count(grid(GridAxisRow())) is None
    assert cell_count(grid(GridAxisRow("seed", "1,2"), GridAxisRow("cfg"))) is None


def test_the_used_axes_are_the_rows_with_a_name_in_order() -> None:
    axes = used_axes(grid(GridAxisRow("seed", "1,2"), GridAxisRow("cfg", "4")))

    assert [(axis.flag, axis.name, axis.values) for axis in axes] == [
        ("x", "seed", ("1", "2")),
        ("y", "cfg", ("4",)),
    ]


def test_the_grid_job_has_the_base_the_axes_and_the_folder(tmp_path: Path) -> None:
    form = grid(GridAxisRow("seed", "1,2"))

    args = grid_args(BASE, form, tmp_path / "g")
    check = grid_args(BASE, form, None, check=True)

    assert args[0] == "grid" and "--model=/m/base.safetensors" in args
    assert "--prompt=a red dress" in args and "--x=seed=1,2" in args
    assert args[-1] == f"--out={tmp_path / 'g'}"
    assert check[-1] == "--check" and not any(a.startswith("--out") for a in check)
    assert "base.safetensors" in grid_job(BASE, form, tmp_path / "g").label


def test_the_image_file_of_the_image_mode_is_not_given_to_a_grid(tmp_path: Path) -> None:
    base = PreviewForm(checkpoint="/m/base.safetensors", prompt="x", out="/tmp/a.png")

    args = grid_args(base, grid(GridAxisRow("seed", "1")), tmp_path / "g")

    assert [a for a in args if a.startswith("--out")] == [f"--out={tmp_path / 'g'}"]


def test_random_seeds_are_distinct_and_as_many_as_asked() -> None:
    picks = iter([5, 5, 9, 1])

    assert random_seeds(3, choose=lambda _below: next(picks)) == "5,9,1"
    assert len(random_seeds(DEFAULT_RANDOM_SEEDS).split(",")) == DEFAULT_RANDOM_SEEDS


def test_a_text_value_given_twice_is_refused() -> None:
    with pytest.raises(InvalidPreviewForm, match="twice"):
        axis_options(BASE, grid(GridAxisRow("prompt", "red,red")))


def test_a_rule_of_the_command_the_page_does_not_word_is_still_said(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anima_merger.preview.grid_axes import AxisError
    from anima_merger.viewmodel import preview_grid_form

    def refuse(*_args: object) -> None:
        raise AxisError("a new rule of grid")

    monkeypatch.setattr(preview_grid_form, "check_axes", refuse)

    with pytest.raises(InvalidPreviewForm, match="a new rule of grid"):
        axis_options(BASE, grid(GridAxisRow("seed", "1")))


def test_a_checkpoint_whose_path_has_a_comma_is_refused_since_grid_would_cut_it() -> None:
    form = grid(GridAxisRow("model", models=("/m/a,b.safetensors", "/m/c.safetensors")))

    with pytest.raises(InvalidPreviewForm, match="comma") as raised:
        axis_options(BASE, form)

    assert raised.value.field == "axis-x"
