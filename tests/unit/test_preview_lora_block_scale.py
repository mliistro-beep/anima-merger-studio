"""The scale of some blocks of a LoRA: which key belongs to which block, and the scaling of the
tensors a LoRA file was read as (no torch needed: any value that can be multiplied)."""

from pathlib import Path

import pytest
import torch

from anima_merger.preview.lora_block_scale import (
    BlockScaleError,
    LoraBlockScaling,
    block_of_key,
    scale_lora_tensors,
    scalings_of,
)
from anima_merger.preview.request import BlockScale, LoraUse, generation_request

LORA = Path("/loras/style.safetensors")


def up(block: int, module: str = "self_attn_q_proj") -> str:
    return f"lora_unet_blocks_{block}_{module}.lora_up.weight"


def down(block: int, module: str = "self_attn_q_proj") -> str:
    return f"lora_unet_blocks_{block}_{module}.lora_down.weight"


def scaling(blocks: tuple[int, ...], value: float = 0.0, count: int = 28) -> LoraBlockScaling:
    return LoraBlockScaling(str(LORA), blocks, value, count)


def tensors(blocks: range) -> dict[str, float]:
    found: dict[str, float] = {}
    for block in blocks:
        found |= {up(block): 2.0, down(block): 3.0, f"lora_unet_blocks_{block}_x.alpha": 8.0}
    return found


def test_the_block_of_an_up_key_comes_from_the_profile_of_the_generation() -> None:
    assert block_of_key(up(0), 28) == 0
    assert block_of_key(up(27, "cross_attn_k_proj"), 28) == 27
    assert block_of_key(up(39, "mlp_layer2"), 40) == 39


@pytest.mark.parametrize(
    "key",
    [
        "lora_unet_blocks_3_self_attn_q_proj.lora_down.weight",
        "lora_unet_blocks_3_self_attn_q_proj.alpha",
        "lora_unet_blocks_3_not_a_module.lora_up.weight",
        "lora_unet_llm_adapter_blocks_2_mlp_layer1.lora_up.weight",
        "lora_te_layers_0_mlp_down_proj.lora_up.weight",
        "diffusion_model.blocks.3.self_attn.q_proj.lora_B.weight",
        "something.lora_up.weight",
    ],
)
def test_a_key_that_is_not_the_up_weight_of_a_block_module_has_no_block(key: str) -> None:
    assert block_of_key(key, 28) is None


def test_a_block_past_the_generation_has_no_block() -> None:
    assert block_of_key(up(28), 28) is None


def test_only_the_up_weights_of_the_chosen_blocks_are_multiplied() -> None:
    found = tensors(range(4))

    scaled = scale_lora_tensors(found, scaling((1, 2), 0.5))

    assert scaled[up(1)] == 1.0 and scaled[up(2)] == 1.0
    assert scaled[up(0)] == 2.0 and scaled[up(3)] == 2.0
    assert {k: v for k, v in scaled.items() if not k.endswith("lora_up.weight")} == {
        k: v for k, v in found.items() if not k.endswith("lora_up.weight")
    }
    assert found[up(1)] == 2.0  # the file's tensors are not changed


def test_a_value_of_zero_and_a_negative_value() -> None:
    assert scale_lora_tensors(tensors(range(2)), scaling((0,), 0.0))[up(0)] == 0.0
    assert scale_lora_tensors(tensors(range(2)), scaling((0,), -1.5))[up(0)] == -3.0


def test_real_tensors_keep_their_dtype_and_scale_by_the_value() -> None:
    weight = torch.ones(4, 2, dtype=torch.bfloat16)

    scaled = scale_lora_tensors({up(5): weight, down(5): weight}, scaling((5,), 0.5))

    assert scaled[up(5)].dtype == torch.bfloat16
    assert torch.equal(scaled[up(5)], weight * 0.5) and scaled[down(5)] is weight


def test_a_chosen_block_with_no_weights_is_an_error_naming_it() -> None:
    with pytest.raises(BlockScaleError, match=r"style.safetensors.*blocks 2, 9.*nothing"):
        scale_lora_tensors(tensors(range(2)) | {up(0): 1.0}, scaling((0, 2, 9)))


def test_a_scale_that_touches_no_key_is_an_error_never_a_silent_reference() -> None:
    with pytest.raises(BlockScaleError, match="no weights"):
        scale_lora_tensors({"lora_unet_other.lora_up.weight": 1.0}, scaling((0,)))
    with pytest.raises(BlockScaleError, match="no weights"):
        scale_lora_tensors({}, scaling((0,)))


def test_peft_keys_that_were_not_renamed_are_not_taken_for_blocks() -> None:
    peft = {"diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight": 1.0}

    with pytest.raises(BlockScaleError, match="renamed"):
        scale_lora_tensors(peft, scaling((0,)))


def test_an_unknown_block_count_is_an_error() -> None:
    with pytest.raises(BlockScaleError, match="30 blocks"):
        scale_lora_tensors(tensors(range(2)), scaling((0,), count=30))


def test_the_scalings_of_a_request_are_read_from_its_loras() -> None:
    other = Path("/loras/other.safetensors")
    request = generation_request(
        {
            "checkpoint": Path("/m/a.safetensors"),
            "blocks": 40,
            "prompt": "p",
            "loras": (
                LoraUse(path=other, strength=0.5),
                LoraUse(path=LORA, block_scale=BlockScale(blocks=(3, 4), value=0.25)),
            ),
        }
    )

    assert scalings_of(request) == (LoraBlockScaling(str(LORA), (3, 4), 0.25, 40),)
    assert scalings_of(generation_request({**request.model_dump(), "loras": ()})) == ()


def test_the_blocks_of_a_file_are_those_of_its_up_keys_with_peft_keys_renamed() -> None:
    from anima_merger.preview.lora_block_scale import touched_blocks

    keys = [
        up(2), down(2), "lora_unet_blocks_2_x.alpha", up(5), down(7),
        "diffusion_model.blocks.9.self_attn.q_proj.lora_B.weight",
        "diffusion_model.blocks.9.self_attn.q_proj.lora_A.weight",
        "diffusion_model.blocks.9.self_attn.q_proj.alpha",
        "lora_unet_llm_adapter_blocks_2_mlp_layer1.lora_up.weight",
    ]  # fmt: skip

    assert touched_blocks(keys, 28) == (2, 5, 9)
    assert touched_blocks([], 28) == ()


def test_the_blocks_of_a_file_of_an_unknown_generation_is_an_error() -> None:
    from anima_merger.preview.lora_block_scale import touched_blocks

    with pytest.raises(BlockScaleError, match="30 blocks"):
        touched_blocks([up(0)], 30)


def test_a_peft_lora_renamed_with_an_alpha_scales_only_its_up_weights() -> None:
    from anima_merger.preview.lora_keys import kohya_names

    peft = {
        "diffusion_model.blocks.3.self_attn.q_proj.lora_B.weight": 4.0,
        "diffusion_model.blocks.3.self_attn.q_proj.lora_A.weight": 5.0,
        "diffusion_model.blocks.3.self_attn.q_proj.alpha": 8.0,
        "diffusion_model.blocks.4.self_attn.q_proj.lora_B.weight": 6.0,
    }
    names = kohya_names(peft)
    renamed = {names.get(key, key): value for key, value in peft.items()}

    scaled = scale_lora_tensors(renamed, scaling((3,), 0.5))

    assert scaled == {
        up(3): 2.0, down(3): 5.0, "lora_unet_blocks_3_self_attn_q_proj.alpha": 8.0, up(4): 6.0,
    }  # fmt: skip


def test_a_scale_over_blocks_the_file_only_partly_has_is_an_error_naming_the_others() -> None:
    with pytest.raises(BlockScaleError, match=r"blocks 0, 1\b"):
        scale_lora_tensors(tensors(range(2, 4)), scaling((0, 1, 2, 3)))
    assert scale_lora_tensors(tensors(range(2, 4)), scaling((2, 3), 0.5))[up(3)] == 1.0
