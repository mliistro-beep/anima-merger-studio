"""The texts saved in a generated PNG: the A1111 line and the app's JSON."""

import json
import os
from pathlib import Path

from anima_merger.preview.image_metadata import (
    PARAMETERS_KEY,
    SETTINGS_KEY,
    ImageMetadata,
    image_metadata,
    png_texts,
)
from anima_merger.preview.noise_version import NOISE_VERSION
from anima_merger.preview.request import GenerationRequest, LoraUse

REQUEST = GenerationRequest(
    checkpoint=Path("/home/someone/models/anima_base.safetensors"),
    blocks=28,
    prompt="a cat, sitting",
    negative_prompt="blurry",
    loras=(
        LoraUse(path=Path("/home/someone/loras/style.safetensors"), strength=0.5),
        LoraUse(path=Path("/home/someone/loras/other.safetensors"), strength=-1.0),
    ),
    seed=7,
)


def test_the_parameters_follow_the_layout_other_programs_read() -> None:
    assert image_metadata(REQUEST, "1.2").parameters == (
        "a cat, sitting <lora:style:0.5> <lora:other:-1.0>\n"
        "Negative prompt: blurry\n"
        "Steps: 30, Sampler: er_sde, CFG scale: 6.5, Seed: 7, Size: 1024x1024, "
        "Model: anima_base, Flow shift: 3.0, Version: Anima Merger Studio 1.2"
    )


def test_without_a_negative_prompt_its_line_is_left_out() -> None:
    plain = REQUEST.model_copy(update={"negative_prompt": "", "loras": ()})

    assert image_metadata(plain, "1.2").parameters.splitlines()[:2] == [
        "a cat, sitting",
        "Steps: 30, Sampler: er_sde, CFG scale: 6.5, Seed: 7, Size: 1024x1024, "
        "Model: anima_base, Flow shift: 3.0, Version: Anima Merger Studio 1.2",
    ]


def test_the_settings_hold_the_whole_request_with_file_names_only() -> None:
    settings = json.loads(image_metadata(REQUEST, "1.2").settings)

    assert settings == {
        "generator": "Anima Merger Studio",
        "noise": NOISE_VERSION,
        "version": "1.2",
        "request": {
            "checkpoint": "anima_base.safetensors",
            "blocks": 28,
            "loras": [
                {"file": "style.safetensors", "strength": 0.5},
                {"file": "other.safetensors", "strength": -1.0},
            ],
            "prompt": "a cat, sitting",
            "negative_prompt": "blurry",
            "width": 1024,
            "height": 1024,
            "steps": 30,
            "cfg": 6.5,
            "flow_shift": 3.0,
            "seed": 7,
            "sampler": "er_sde",
        },
    }
    assert "/home/someone" not in image_metadata(REQUEST, "1.2").settings
    assert "/home/someone" not in image_metadata(REQUEST, "1.2").parameters


def test_the_hashes_of_the_files_are_saved_when_they_are_known() -> None:
    hashes = {"anima_base.safetensors": "ab" * 32}

    settings = json.loads(image_metadata(REQUEST, "1.2", hashes).settings)

    assert settings["sha256"] == hashes


def test_the_png_gets_one_text_chunk_for_each_and_empty_ones_are_left_out() -> None:
    assert png_texts("the line", "{}") == {PARAMETERS_KEY: "the line", SETTINGS_KEY: "{}"}
    assert png_texts("", "{}") == {SETTINGS_KEY: "{}"}
    assert png_texts("", "") == {}
    assert (PARAMETERS_KEY, SETTINGS_KEY) == ("parameters", "anima_merger_studio")
    assert ImageMetadata("a", "b").settings == "b"


def test_file_names_with_invalid_bytes_are_escaped_so_the_texts_can_be_saved() -> None:
    bad = Path(os.fsdecode(b"/m/ba\xffd.safetensors"))
    lora = Path(os.fsdecode(b"/l/st\x80yle.safetensors"))
    # the request itself refuses such paths today; built without validation, the texts must
    # still be savable (defence in depth: a later change of the validation must not break it)
    request = REQUEST.model_copy(
        update={"checkpoint": bad, "loras": (LoraUse.model_construct(path=lora, strength=1.0),)}
    )

    metadata = image_metadata(request, "1.2", {bad.name: "ab"})

    for text in (metadata.parameters, metadata.settings):
        text.encode("utf-8")  # no lone surrogate is left
    assert "Model: ba\\xffd," in metadata.parameters
    assert "<lora:st\\x80yle:1.0>" in metadata.parameters
    assert json.loads(metadata.settings)["request"]["checkpoint"] == "ba\\xffd.safetensors"


def test_a_block_scale_is_in_the_parameters_and_in_the_settings_of_its_lora_only() -> None:
    from anima_merger.preview.request import BlockScale

    scaled = REQUEST.model_copy(
        update={
            "loras": (
                LoraUse(
                    path=Path("/x/style.safetensors"),
                    strength=0.5,
                    block_scale=BlockScale(blocks=(0, 1, 2, 5), value=0.0),
                ),
                LoraUse(path=Path("/x/other.safetensors")),
            )
        }
    )

    metadata = image_metadata(scaled, "1.2")

    assert "LoRA block scale: style blocks 0-2,5 x0, " in metadata.parameters
    loras = json.loads(metadata.settings)["request"]["loras"]
    assert loras[0]["block_scale"] == {"blocks": [0, 1, 2, 5], "value": 0.0}
    assert "block_scale" not in loras[1]
    assert "block scale" not in image_metadata(REQUEST, "1.2").parameters


def test_a_lora_name_with_commas_does_not_break_the_parameters_line() -> None:
    from anima_merger.preview.request import BlockScale

    scaled = REQUEST.model_copy(
        update={
            "loras": (
                LoraUse(
                    path=Path("/x/a, b,c.d.safetensors"),
                    block_scale=BlockScale(blocks=(3,), value=0.1234567),
                ),
            )
        }
    )

    parameters = image_metadata(scaled, "1.2").parameters

    assert "LoRA block scale: a b c.d blocks 3 x0.1234567, Version:" in parameters
