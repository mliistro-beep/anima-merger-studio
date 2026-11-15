"""The texts saved in the image of a temporary merge."""

import json
from pathlib import Path

from anima_merger.preview.image_metadata import image_metadata
from anima_merger.preview.request import GenerationRequest, LoraUse, MergeUse

A = Path("/secret/folder/Model A.safetensors")
B = Path("/other/place/b.safetensors")
HASHES = {"Model A.safetensors": "a" * 64, "b.safetensors": "b" * 64, "style.safetensors": "c" * 64}


def request(**merge: object) -> GenerationRequest:
    use = MergeUse(
        **{"sources": (A, B), "method": "weighted_sum", "weights": "global=0.5"} | merge  # type: ignore[arg-type]
    )
    return GenerationRequest(
        checkpoint=A,
        blocks=28,
        prompt="a cat",
        loras=(LoraUse(path=Path("/l/style.safetensors")),),
        merge=use,
    )


def test_the_model_field_says_it_is_a_temporary_merge_of_the_file_names() -> None:
    made = image_metadata(request(), "1.0", HASHES)

    assert "Model: temporary merge of Model A + b," in made.parameters
    assert "/secret" not in made.parameters and "/other" not in made.parameters
    assert "<lora:style:1.0>" in made.parameters


def test_three_sources_are_all_named_in_order() -> None:
    third = Path("/x/c.safetensors")
    made = image_metadata(request(sources=(A, B, third), method="add_difference"), "1.0")

    assert "Model: temporary merge of Model A + b + c," in made.parameters


def test_the_json_has_what_is_needed_to_redo_the_merge() -> None:
    made = image_metadata(request(preset="ramp_up", weights=None, low=0.2, high=0.8), "1.0", HASHES)

    settings = json.loads(made.settings)
    entry = settings["request"]
    assert entry["checkpoint"] == "temporary merge of Model A + b"
    assert entry["merge"] == {
        "sources": [
            {"file": "Model A.safetensors", "sha256": "a" * 64},
            {"file": "b.safetensors", "sha256": "b" * 64},
        ],
        "method": "weighted_sum",
        "weights": None,
        "preset": "ramp_up",
        "random_seed": None,
        "low": 0.2,
        "high": 0.8,
        "new_blocks": "keep_a",
    }
    assert entry["blocks"] == 28
    assert settings["sha256"] == HASHES
    assert "/secret" not in made.settings and "/other" not in made.settings


def test_without_hashes_the_sources_have_names_only() -> None:
    made = image_metadata(request(random_seed=7, weights=None), "1.0")

    entry = json.loads(made.settings)["request"]["merge"]
    assert entry["sources"] == [{"file": "Model A.safetensors"}, {"file": "b.safetensors"}]
    assert entry["random_seed"] == 7
    assert "sha256" not in json.loads(made.settings)


def test_two_sources_with_the_same_name_keep_their_own_hash() -> None:
    other = Path("/elsewhere/Model A.safetensors")
    hashes = {"Model A.safetensors": "1" * 64, "Model A.safetensors (2)": "2" * 64}

    made = image_metadata(request(sources=(A, other)), "1.0", hashes)

    sources = json.loads(made.settings)["request"]["merge"]["sources"]
    assert [entry["sha256"] for entry in sources] == ["1" * 64, "2" * 64]


def test_the_same_content_under_one_name_is_one_hash() -> None:
    other = Path("/elsewhere/Model A.safetensors")
    hashes = {"Model A.safetensors": "1" * 64}

    made = image_metadata(request(sources=(A, other)), "1.0", hashes)

    sources = json.loads(made.settings)["request"]["merge"]["sources"]
    assert [entry["sha256"] for entry in sources] == ["1" * 64, "1" * 64]


def test_an_image_without_a_merge_is_as_before() -> None:
    plain = GenerationRequest(checkpoint=A, blocks=28, prompt="p")

    made = image_metadata(plain, "1.0")

    assert "Model: Model A," in made.parameters
    assert "merge" not in json.loads(made.settings)["request"]
