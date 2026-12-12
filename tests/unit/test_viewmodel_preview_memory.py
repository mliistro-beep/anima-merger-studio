"""The Preview form remembered between runs of the app."""

import json

import pytest

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.preview_form import MAX_PAGE_LORAS, PreviewForm
from anima_merger.viewmodel.preview_memory import (
    MEMORY_VERSION,
    forget_output,
    form_from_text,
    form_to_text,
)


def test_a_form_comes_back_as_it_was_saved_except_the_image_file() -> None:
    form = PreviewForm(
        checkpoint="/m/a.safetensors",
        prompt="1girl",
        negative="blurry",
        prompt_template="masterpiece, {PROMPT}",
        negative_template="lowres",
        loras=(BakeLoraRow(path="/l/x.safetensors", strength="0.8", triggers="acl"),),
        seed="7",
        size_format="custom",
        width="640",
        height="960",
        steps="20",
        cfg="5",
        sampler="euler",
        flow_shift="2.5",
        out="/o/x.png",
        no_hash=True,
    )

    assert form_from_text(form_to_text(form)) == forget_output(form)
    assert forget_output(form).out == ""


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "not json",
        "[]",
        json.dumps({"version": MEMORY_VERSION + 1, "prompt": "x"}),
        json.dumps({"version": MEMORY_VERSION, "prompt": 3}),
        json.dumps({"version": MEMORY_VERSION, "prompt": "x" * 100_000}),
        json.dumps({"version": MEMORY_VERSION, "loras": [{"path": "x"}] * (MAX_PAGE_LORAS + 1)}),
        b"bytes",
    ],
)
def test_what_cannot_be_trusted_gives_an_empty_form(text: object) -> None:
    assert form_from_text(text) == PreviewForm()


def test_unknown_fields_of_a_newer_save_are_ignored() -> None:
    text = json.dumps({"version": MEMORY_VERSION, "prompt": "x", "later": 1})

    assert form_from_text(text) == PreviewForm(prompt="x")


@pytest.mark.parametrize(
    "too_long",
    [
        PreviewForm(prompt="x" * 4001),
        PreviewForm(seed="1" * 65),
        PreviewForm(checkpoint="/" + "m" * 4096),
    ],
)
def test_a_form_past_the_limits_is_not_turned_into_text(too_long: PreviewForm) -> None:
    """It could not be read back, and would take the place of the last good text."""
    assert form_to_text(too_long) is None
