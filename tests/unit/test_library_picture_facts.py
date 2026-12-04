import json
from pathlib import Path

import pytest

from anima_merger.library.model import MAX_PICTURE_LORAS, MAX_TEXT_CHARS, PictureLora
from anima_merger.library.picture_facts import (
    MERGER_KEY,
    STUDIO_KEY,
    SampleName,
    beside_picture,
    picture_from_texts,
    sample_name,
)

SHA = "c" * 64
WHERE = Path("/l/acl/sample/x.png")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("acl_e000002_00_20261122083834_42.png", SampleName("acl", 2, None, 42)),
        ("my_lora_v2_e000010_03_20261122083834.png", SampleName("my_lora_v2", 10, None, None)),
        ("acl_000500_01_20261122083834_7.png", SampleName("acl", None, 500, 7)),
        ("e000001_00_20261122083834_5.png", SampleName(None, 1, None, 5)),
        ("ACL_E000002_00_20261122083834_42.PNG", None),
        ("acl_e2_00_20261122083834_42.png", None),
        ("acl.png", None),
        ("acl_e000002_00_20261122083834_42.jpg", None),
    ],
)
def test_the_name_of_a_training_sample_is_read(name: str, expected: SampleName | None) -> None:
    assert sample_name(name) == expected


def test_a_sample_of_the_training_tool_is_known_by_its_name() -> None:
    picture = picture_from_texts(
        Path("/l/acl/sample/acl_e000002_00_20261122083834_42.png"), 10, 5, {}, in_sample=True
    )

    assert picture is not None and picture.kind == "sample"
    assert (picture.run_name, picture.epoch, picture.steps, picture.seed) == ("acl", 2, None, 42)
    assert picture.loras == () and picture.prompt is None


def test_a_name_like_a_sample_outside_a_sample_folder_is_not_kept() -> None:
    name = Path("/i/acl_e000002_00_20261122083834_42.png")

    assert picture_from_texts(name, 10, 5, {}, in_sample=False) is None


def test_an_image_of_this_app_keeps_its_loras_hashes_prompt_and_seed() -> None:
    settings = {
        "generator": "Anima Merger Studio",
        "request": {
            "loras": [{"file": "acl.safetensors"}, {"file": "ngl.safetensors"}],
            "prompt": "1girl,\n  smile",
            "seed": 42,
        },
        "sha256": {"acl.safetensors": SHA, "anima.safetensors": "d" * 64},
    }

    picture = picture_from_texts(WHERE, 10, 5, {MERGER_KEY: json.dumps(settings)}, in_sample=True)

    assert picture is not None and picture.kind == "generated"
    assert picture.loras == (
        PictureLora(name="acl.safetensors", sha256=SHA),
        PictureLora(name="ngl.safetensors"),
    )
    assert (picture.prompt, picture.seed, picture.generator) == (
        "1girl, smile",
        42,
        "Anima Merger Studio",
    )


def test_an_image_of_lora_studio_keeps_the_enabled_loras_by_file_name() -> None:
    entry = {
        "prompt": "p",
        "seed": 7,
        "loras": [
            {"path": "/home/u/loras/acl.safetensors", "enabled": True},
            {"path": "C:\\loras\\ngl.safetensors"},
            {"path": "off.safetensors", "enabled": False},
        ],
    }

    picture = picture_from_texts(
        WHERE, 1, 1, {STUDIO_KEY: json.dumps({"entry": entry})}, in_sample=False
    )

    assert picture is not None and picture.generator == "Anima LoRA Studio"
    assert [lora.name for lora in picture.loras] == ["acl.safetensors", "ngl.safetensors"]
    assert picture.seed == 7


@pytest.mark.parametrize(
    "text",
    [
        "{nope",
        "[]",
        json.dumps({"request": 5}),
        json.dumps({"request": {"loras": 5}}),
        json.dumps({"request": {"loras": [5, {"file": 3}, {"file": ""}]}}),
        json.dumps({"request": {"loras": []}}),
    ],
)
def test_an_image_without_readable_loras_is_not_kept(text: str) -> None:
    assert picture_from_texts(WHERE, 1, 1, {MERGER_KEY: text}, in_sample=False) is None


def test_wrong_values_beside_the_loras_are_left_out() -> None:
    settings = {
        "request": {"loras": [{"file": "a.safetensors"}], "prompt": 5, "seed": True},
        "sha256": {"a.safetensors": "NOT-A-HASH"},
    }

    picture = picture_from_texts(WHERE, 1, 1, {MERGER_KEY: json.dumps(settings)}, in_sample=False)

    assert picture is not None
    assert picture.loras == (PictureLora(name="a.safetensors"),)
    assert (picture.prompt, picture.seed) == (None, None)


def test_a_negative_seed_or_a_hash_map_of_another_shape_is_left_out() -> None:
    settings = {"request": {"loras": [{"file": "a.safetensors"}], "seed": -1}, "sha256": [1]}

    picture = picture_from_texts(WHERE, 1, 1, {MERGER_KEY: json.dumps(settings)}, in_sample=False)

    assert picture is not None and picture.seed is None and picture.loras[0].sha256 is None


def test_names_and_prompts_are_escaped_shortened_and_bounded() -> None:
    loras = [{"file": f"l{number}.safetensors"} for number in range(MAX_PICTURE_LORAS + 5)]
    loras += [{"file": "l0.safetensors"}, {"file": "bad\u202ename.safetensors"}]
    settings = {"request": {"loras": loras, "prompt": "x" * (MAX_TEXT_CHARS * 2)}}

    picture = picture_from_texts(WHERE, 1, 1, {MERGER_KEY: json.dumps(settings)}, in_sample=False)

    assert picture is not None and len(picture.loras) == MAX_PICTURE_LORAS
    assert len({lora.name for lora in picture.loras}) == MAX_PICTURE_LORAS
    assert picture.prompt is not None and len(picture.prompt) == MAX_TEXT_CHARS


def test_a_lora_name_with_invisible_characters_is_escaped() -> None:
    settings = {"request": {"loras": [{"file": "bad\u202ename.safetensors"}]}}

    picture = picture_from_texts(WHERE, 1, 1, {MERGER_KEY: json.dumps(settings)}, in_sample=False)

    assert picture is not None and picture.loras[0].name == "bad<U+202E>name.safetensors"


def test_this_app_wins_over_lora_studio_and_the_sample_name() -> None:
    ours = json.dumps({"request": {"loras": [{"file": "a.safetensors"}]}})
    theirs = json.dumps({"entry": {"loras": [{"path": "b.safetensors"}]}})
    path = Path("/l/acl/sample/acl_e000002_00_20261122083834_42.png")

    picture = picture_from_texts(path, 1, 1, {MERGER_KEY: ours, STUDIO_KEY: theirs}, in_sample=True)

    assert picture is not None and picture.loras[0].name == "a.safetensors"


def test_a_lora_studio_entry_of_another_shape_falls_back_to_the_sample_name() -> None:
    path = Path("/l/acl/sample/acl_e000002_00_20261122083834_42.png")

    picture = picture_from_texts(path, 1, 1, {STUDIO_KEY: json.dumps({"entry": 3})}, in_sample=True)

    assert picture is not None and picture.kind == "sample"


def test_a_picture_beside_a_file_has_only_its_place() -> None:
    picture = beside_picture(Path("/l/acl/acl.preview.png"), 3, 4)

    assert (picture.kind, picture.size, picture.mtime_ns, picture.loras) == ("beside", 3, 4, ())


def test_json_nested_too_deep_is_no_settings() -> None:
    deep = "[" * 200_000

    assert picture_from_texts(WHERE, 1, 1, {MERGER_KEY: deep}, in_sample=False) is None
