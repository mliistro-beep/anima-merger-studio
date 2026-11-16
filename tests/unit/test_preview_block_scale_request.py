"""The scale of some blocks of a LoRA, as a part of the request of an image."""

from pathlib import Path

import pytest

from anima_merger.preview.grid_cells import load_key, request_values
from anima_merger.preview.request import (
    BlockScale,
    GenerationRequestError,
    LoraUse,
    generation_request,
)

CHECKPOINT = Path("/models/anima.safetensors")
LORA = Path("/loras/style.safetensors")
OTHER = Path("/loras/other.safetensors")


def request(*loras: LoraUse, blocks: int = 28):  # type: ignore[no-untyped-def]
    return generation_request(
        {"checkpoint": CHECKPOINT, "blocks": blocks, "prompt": "a cat", "loras": loras}
    )


def test_a_lora_can_carry_a_scale_for_some_blocks() -> None:
    scale = BlockScale(blocks=(0, 1, 2), value=0.0)

    made = request(LoraUse(path=LORA, strength=0.8, block_scale=scale))

    assert made.loras[0].block_scale == scale
    assert request(LoraUse(path=LORA)).loras[0].block_scale is None


@pytest.mark.parametrize(
    "bad",
    [
        {"blocks": (), "value": 0.0},
        {"blocks": (2, 1), "value": 0.0},
        {"blocks": (1, 1), "value": 0.0},
        {"blocks": (-1,), "value": 0.0},
        {"blocks": (1,), "value": 11.0},
        {"blocks": (1,), "value": float("nan")},
    ],
)
def test_a_scale_needs_sorted_distinct_blocks_and_a_sane_value(bad: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        BlockScale(**bad)  # type: ignore[arg-type]


def test_negative_and_partial_values_are_allowed() -> None:
    assert BlockScale(blocks=(3,), value=-0.5).value == -0.5
    assert BlockScale(blocks=(3,), value=0.25).value == 0.25


def test_a_block_past_the_checkpoint_is_refused_naming_the_count() -> None:
    use = LoraUse(path=LORA, block_scale=BlockScale(blocks=(27, 28), value=0.0))

    with pytest.raises(GenerationRequestError, match="28 blocks"):
        request(use)
    assert request(use, blocks=40).blocks == 40


def test_the_same_lora_cannot_be_scaled_and_listed_twice() -> None:
    scaled = LoraUse(path=LORA, block_scale=BlockScale(blocks=(0,), value=0.0))

    with pytest.raises(GenerationRequestError, match="more than once"):
        request(scaled, LoraUse(path=LORA, strength=0.5))


def test_the_values_of_a_request_keep_the_scale_when_it_is_made_again() -> None:
    scale = BlockScale(blocks=(4, 5), value=0.0)
    made = request(LoraUse(path=LORA, block_scale=scale), LoraUse(path=OTHER))

    again = generation_request(request_values(made))

    assert again == made and again.loras[0].block_scale == scale


def test_cells_with_another_scale_load_the_model_separately() -> None:
    plain = request(LoraUse(path=LORA))
    zero = request(LoraUse(path=LORA, block_scale=BlockScale(blocks=(0,), value=0.0)))
    half = request(LoraUse(path=LORA, block_scale=BlockScale(blocks=(0,), value=0.5)))
    zero_again = request(LoraUse(path=LORA, block_scale=BlockScale(blocks=(0,), value=0.0)))

    keys = [load_key(r) for r in (plain, zero, half, zero_again)]

    assert len({*keys}) == 3 and keys[1] == keys[3]


def test_a_lora_listed_again_through_a_link_is_the_same_file(tmp_path: Path) -> None:
    real = tmp_path / "style.safetensors"
    real.write_bytes(b"")
    link = tmp_path / "link.safetensors"
    link.symlink_to(real)
    scaled = LoraUse(path=real, block_scale=BlockScale(blocks=(0,), value=0.0))

    with pytest.raises(GenerationRequestError, match=r"style\.safetensors.*once"):
        request(scaled, LoraUse(path=link, strength=0.5))


def test_the_message_of_a_repeated_lora_names_it_and_says_what_to_do() -> None:
    scaled = LoraUse(path=LORA, block_scale=BlockScale(blocks=(0,), value=0.0))

    with pytest.raises(GenerationRequestError) as caught:
        request(scaled, LoraUse(path=LORA, strength=0.5))

    assert "style.safetensors" in str(caught.value)
    assert "once" in str(caught.value) and "strengths" in str(caught.value)
