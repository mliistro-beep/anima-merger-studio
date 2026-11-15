"""The request of one image: its defaults and what it refuses."""

from pathlib import Path

import pytest

from anima_merger.preview.request import (
    GenerationRequest,
    GenerationRequestError,
    LoraUse,
    generation_request,
)

CHECKPOINT = Path("/models/anima.safetensors")
LORA = Path("/loras/style.safetensors")


def request(**changes: object) -> GenerationRequest:
    return generation_request({"checkpoint": CHECKPOINT, "blocks": 28, "prompt": "a cat"} | changes)


def test_the_defaults_are_those_of_the_reconnaissance() -> None:
    made = request()

    assert (made.width, made.height, made.steps, made.cfg, made.seed) == (1024, 1024, 30, 6.5, 42)
    assert (made.sampler, made.flow_shift, made.negative_prompt, made.loras) == (
        "er_sde",
        3.0,
        "",
        (),
    )


def test_another_size_is_accepted_when_its_sides_are_multiples_of_32() -> None:
    made = request(width=768, height=1280)

    assert (made.width, made.height) == (768, 1280)


def test_a_request_cannot_be_changed() -> None:
    with pytest.raises(ValueError, match="frozen"):
        request().seed = 7  # type: ignore[misc]


def test_loras_keep_their_order_and_their_strength() -> None:
    other = Path("/loras/other.safetensors")
    made = request(loras=(LoraUse(path=LORA, strength=0.5), LoraUse(path=other)))

    assert [(lora.path, lora.strength) for lora in made.loras] == [(LORA, 0.5), (other, 1.0)]


def test_loras_read_back_from_json_as_a_list_are_accepted() -> None:
    made = request(loras=[LoraUse(path=LORA, strength=0.5)])

    assert made.loras == (LoraUse(path=LORA, strength=0.5),)


def test_a_prompt_may_hold_new_lines_and_any_script() -> None:
    assert request(prompt="un gatto\n猫 🐈").prompt == "un gatto\n猫 🐈"


def test_a_negative_strength_is_allowed() -> None:
    assert LoraUse(path=LORA, strength=-0.5).strength == -0.5


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"prompt": ""}, "prompt"),
        ({"prompt": "x" * 4001}, "prompt"),
        ({"prompt": "a\x00b"}, "cannot be passed"),
        ({"negative_prompt": "a\ud800b"}, "negative_prompt"),
        ({"checkpoint": Path("models/anima.safetensors")}, "full path"),
        ({"checkpoint": Path("/models/anima.ckpt")}, ".safetensors"),
        ({"blocks": 2}, "blocks"),
        ({"width": 1000}, "multiple of 32"),
        ({"height": 224}, "height"),
        ({"width": 4128}, "width"),
        ({"steps": 0}, "steps"),
        ({"steps": 201}, "steps"),
        ({"cfg": -1.0}, "cfg"),
        ({"cfg": float("nan")}, "cfg"),
        ({"flow_shift": 0.0}, "flow_shift"),
        ({"seed": -1}, "seed"),
        ({"seed": 2**32}, "seed"),
        ({"sampler": "dpm"}, "sampler"),
        ({"steps": "30"}, "steps"),
        ({"unknown": 1}, "unknown"),
    ],
)
def test_values_that_cannot_be_used_are_refused_with_their_name(
    changes: dict[str, object], problem: str
) -> None:
    with pytest.raises(GenerationRequestError, match=problem) as caught:
        request(**changes)

    assert "The image cannot be generated with these values" in str(caught.value)


def test_a_lora_must_be_a_safetensors_file_with_a_finite_strength() -> None:
    with pytest.raises(ValueError, match=".safetensors"):
        LoraUse(path=Path("/loras/style.pt"))
    with pytest.raises(ValueError, match="strength"):
        LoraUse(path=LORA, strength=float("inf"))
    with pytest.raises(ValueError, match="strength"):
        LoraUse(path=LORA, strength=11.0)


@pytest.mark.parametrize("name", ["style.SAFETENSORS", "style.Safetensors"])
def test_only_the_lowercase_suffix_is_accepted_and_the_message_says_to_rename(name: str) -> None:
    # sd-scripts tells the format with a case-sensitive check and otherwise loads a pickle
    with pytest.raises(GenerationRequestError, match=r"rename it to .*\.safetensors") as caught:
        request(checkpoint=Path("/models") / name)
    assert "lowercase" in str(caught.value)
    with pytest.raises(ValueError, match=r"rename it to .*\.safetensors"):
        LoraUse(path=Path("/loras") / name)


def test_too_many_loras_are_refused() -> None:
    loras = tuple(LoraUse(path=Path(f"/loras/{n}.safetensors")) for n in range(17))

    with pytest.raises(GenerationRequestError, match="loras"):
        request(loras=loras)
