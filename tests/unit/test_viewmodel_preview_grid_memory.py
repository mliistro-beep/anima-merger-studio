"""The axes of the Grid mode and the chosen mode, remembered between runs of the app."""

import json

import pytest

from anima_merger.viewmodel.preview_blocks_form import BlocksForm
from anima_merger.viewmodel.preview_grid_form import GridAxisRow, GridForm
from anima_merger.viewmodel.preview_grid_memory import (
    BLOCKS_MODE,
    GRID_MODE,
    IMAGE_MODE,
    blocks_from_text,
    blocks_to_text,
    grid_from_text,
    grid_to_text,
    mode_from_text,
)

FORM = GridForm(
    x=GridAxisRow("seed", "1,2,3"),
    y=GridAxisRow("model", models=("/m/a.safetensors", "/m/b.safetensors")),
    z=GridAxisRow("scale", "0,1"),
    scale_blocks="12-15",
    scale_lora="2",
)


def saved(form: GridForm) -> str:
    text = grid_to_text(form)
    assert text is not None
    return text


def test_the_axes_come_back_as_they_were() -> None:
    assert grid_from_text(grid_to_text(FORM)) == FORM


@pytest.mark.parametrize(
    "text",
    [None, 3, "", "{", "[]", json.dumps({"version": 99}), json.dumps({"version": 1, "x": 5})],
)
def test_a_text_that_cannot_be_trusted_gives_the_default_axes(text: object) -> None:
    assert grid_from_text(text) == GridForm()


def test_a_value_too_long_is_not_taken() -> None:
    stored = json.loads(saved(FORM))
    stored["x"]["values"] = "1," * 5000

    assert grid_from_text(json.dumps(stored)) == GridForm()


def test_the_mode_is_one_of_those_the_page_has() -> None:
    assert mode_from_text(GRID_MODE) == GRID_MODE
    assert mode_from_text("explore") == IMAGE_MODE  # not made yet
    assert mode_from_text(None) == IMAGE_MODE


def test_a_model_path_too_long_is_not_taken() -> None:
    stored = json.loads(saved(FORM))
    stored["y"]["models"] = ["/" + "a" * 5000 + ".safetensors"]

    assert grid_from_text(json.dumps(stored)) == GridForm()


def test_axes_too_long_to_keep_are_not_saved_and_nothing_is_raised() -> None:
    assert grid_to_text(GridForm(x=GridAxisRow("prompt", "a," * 3000))) is None
    assert (
        grid_to_text(GridForm(x=GridAxisRow("model", models=("/m/a.safetensors",) * 101))) is None
    )


@pytest.mark.parametrize("name", ["bogus", "strength0", "strength1x"])
def test_an_axis_name_the_page_does_not_know_is_dropped(name: str) -> None:
    stored = json.loads(saved(FORM))
    stored["x"]["name"] = name
    stored["y"]["name"] = name

    form = grid_from_text(json.dumps(stored))

    assert form.x == GridForm().x and form.y == GridAxisRow()
    assert form.z == FORM.z


def test_the_options_of_the_blocks_mode_come_back_as_they_were() -> None:
    form = BlocksForm(
        lora="2", groups="6", value="0.5", blocks="0-10", lora_path="/l/b.safetensors"
    )

    assert blocks_from_text(blocks_to_text(form)) == form
    assert mode_from_text(BLOCKS_MODE) == BLOCKS_MODE


@pytest.mark.parametrize(
    "text", [None, "", "{", json.dumps({"version": 1, "groups": 5}), json.dumps({"version": 2})]
)
def test_blocks_options_that_cannot_be_trusted_give_the_defaults(text: object) -> None:
    assert blocks_from_text(text) == BlocksForm()


def test_blocks_options_too_long_to_keep_are_not_saved() -> None:
    assert blocks_to_text(BlocksForm(blocks="1," * 5000)) is None
