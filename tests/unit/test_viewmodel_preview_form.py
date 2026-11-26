"""The Preview form as the arguments of `generate`."""

import os
from pathlib import Path

import pytest

from anima_merger.preview.request import GenerationRequest
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.preview_form import (
    DEFAULTS,
    MAX_PAGE_LORAS,
    InvalidPreviewForm,
    PreviewForm,
    final_negative,
    final_prompt,
    generate_args,
    generate_job,
    image_size,
    parse_cfg,
    parse_flow_shift,
    parse_seed,
    parse_side,
    parse_steps,
    preview_target,
)

CKPT = "/m/anima.safetensors"


def form(**changes: object) -> PreviewForm:
    base = PreviewForm(checkpoint=CKPT, prompt="1girl")
    return PreviewForm(**{**base.__dict__, **changes})


def test_the_defaults_are_those_of_the_request() -> None:
    fields = GenerationRequest.model_fields
    for name in ("steps", "cfg", "seed", "sampler", "flow_shift"):
        assert getattr(DEFAULTS, name) == fields[name].default
    assert (DEFAULTS.width, DEFAULTS.height) == (fields["width"].default, fields["height"].default)
    assert MAX_PAGE_LORAS == 8


def test_a_plain_form_gives_the_model_the_prompt_the_size_and_the_seed() -> None:
    args = generate_args(form(seed="7"))

    assert args == (
        "generate",
        f"--model={CKPT}",
        "--prompt=1girl",
        "--width=1024",
        "--height=1024",
        "--seed=7",
    )


def test_check_is_added_and_an_empty_seed_is_left_to_the_command() -> None:
    args = generate_args(form(), check=True)

    assert args[-1] == "--check"
    assert not any(arg.startswith("--seed") for arg in args)


def test_the_prompt_and_the_negative_are_composed_with_templates_and_triggers() -> None:
    row = BakeLoraRow(path="/l/a.safetensors", strength="0.8", triggers="mychar")
    value = form(
        prompt="smile",
        negative="blurry",
        prompt_template="masterpiece, {PROMPT}",
        negative_template="lowres, {PROMPT}",
        loras=(row,),
    )

    args = generate_args(value)

    assert final_prompt(value) == "masterpiece, mychar, smile"
    assert final_negative(value) == "lowres, blurry"
    assert "--prompt=masterpiece, mychar, smile" in args
    assert "--negative=lowres, blurry" in args
    assert "--lora=/l/a.safetensors" in args and "--strength=0.8" in args
    assert args.index("--lora=/l/a.safetensors") < args.index("--strength=0.8")


def test_a_prompt_that_starts_with_a_dash_stays_one_value() -> None:
    assert "--prompt=-x" in generate_args(form(prompt="-x"))


def test_the_advanced_values_are_given_only_when_typed() -> None:
    args = generate_args(
        form(steps="20", cfg="5", sampler="euler", flow_shift="2.5", out="/o/x.png", no_hash=True)
    )

    for option in ("--steps=20", "--cfg=5.0", "--sampler=euler", "--flow-shift=2.5"):
        assert option in args
    assert "--out=/o/x.png" in args and "--no-hash" in args
    assert not any(arg.startswith("--steps") for arg in generate_args(form()))


def test_a_custom_size_is_read_from_width_and_height() -> None:
    assert image_size(form(size_format="custom", width="640", height="960")) == (640, 960)
    assert image_size(form(size_format="landscape")) == (1216, 832)
    assert image_size(form(size_format="custom")) == (1024, 1024)


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"checkpoint": " "}, "checkpoint"),
        ({"prompt": "", "prompt_template": ""}, "prompt"),
        ({"prompt": "x" * 4001}, "prompt"),
        ({"negative": "x" * 4001}, "negative"),
        ({"loras": (BakeLoraRow(),)}, "lora-0"),
        ({"loras": tuple(BakeLoraRow(path=f"/l/{n}.safetensors") for n in range(9))}, "loras"),
        ({"size_format": "custom", "width": "100"}, "width"),
        ({"size_format": "custom", "height": "1000"}, "height"),
        ({"sampler": "dpm"}, "sampler"),
        ({"out": "/o/x.jpg"}, "out"),
    ],
)
def test_what_cannot_be_written_is_refused_with_its_field(
    changes: dict[str, object], field: str
) -> None:
    with pytest.raises(InvalidPreviewForm) as raised:
        generate_args(form(**changes))

    assert raised.value.field == field
    assert str(raised.value)


@pytest.mark.parametrize(
    ("read", "good", "value", "bad"),
    [
        (parse_seed, "42", 42, ["-1", "4294967296", "1.5", "x", "1" * 13]),
        (parse_steps, "30", 30, ["0", "201", "3.0"]),
        (parse_side, "1024", 1024, ["224", "4128", "1000", "abc"]),
        (parse_cfg, "6.5", 6.5, ["-1", "30.5", "nan", "1,5"]),
        (parse_flow_shift, "3", 3.0, ["0", "20.5", "inf"]),
    ],
)
def test_numbers_are_read_within_their_limits(read, good, value, bad) -> None:  # type: ignore[no-untyped-def]
    assert read(good, "field") == value
    assert read(" ", "field") is None
    for text in bad:
        with pytest.raises(InvalidPreviewForm):
            read(text, "field")


def test_the_target_is_absolute_or_none() -> None:
    assert preview_target(form()) is None
    assert preview_target(form(out="x.png")) == Path(os.path.abspath("x.png"))


def test_the_job_has_a_label_for_the_queue() -> None:
    assert "anima" in generate_job(form()).label
    assert generate_job(form(), check=True).args[-1] == "--check"
    assert generate_job(form(), check=True).label != generate_job(form()).label
