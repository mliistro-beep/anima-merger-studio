"""count_anima_modules: how many modules of a LoRA file belong to Anima (headers only)."""

from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import read_header
from anima_merger.core.lora_format import count_anima_modules
from tests.st_files import write_safetensors
from tests.synthetic import lora_modules, write_lora

PROFILE = build_profile(GENERATIONS[28])


def _count(path: Path) -> int:
    return count_anima_modules(read_header(path), PROFILE)


def _write(path: Path, keys: list[str]) -> Path:
    tensors = {key: ("F16", (2, 2)) for key in keys}
    return write_safetensors(path, tensors)


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_counts_the_dit_modules_of_an_anima_lora(tmp_path: Path, fmt: str) -> None:
    path = write_lora(tmp_path / "a.safetensors", blocks=28, fmt=fmt)  # type: ignore[arg-type]
    assert _count(path) == len(lora_modules(28))


def test_counts_the_text_encoder_modules_too(tmp_path: Path) -> None:
    plain = write_lora(tmp_path / "a.safetensors", blocks=28)
    with_te = write_lora(tmp_path / "b.safetensors", blocks=28, text_encoder=True)
    assert _count(with_te) - _count(plain) == 196


def test_a_flux_lora_has_none(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "f.safetensors",
        [
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight",
            "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight",
        ],
    )
    assert _count(path) == 0


def test_an_sdxl_lora_has_none(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "x.safetensors",
        [
            "lora_unet_input_blocks_4_1_proj_in.lora_down.weight",
            "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
            "lora_te_text_model_encoder_layers_0_mlp_fc1.lora_up.weight",
        ],
    )
    assert _count(path) == 0


def test_a_peft_lora_of_another_model_has_none(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "p.safetensors",
        ["diffusion_model.double_blocks.0.attn.lora_A.weight"],
    )
    assert _count(path) == 0


def test_stray_keys_next_to_anima_modules_do_not_hide_them(tmp_path: Path) -> None:
    keys = [
        "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
        "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight",
        "lora_unet_double_blocks_0_x.lora_down.weight",
    ]
    assert _count(_write(tmp_path / "m.safetensors", keys)) == 1


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        (["lora_unet_blocks_0_self_attn_q_proj.hada_w1_a", "lora_unet_blocks_0_x.hada_w1_b"], 1),
        (
            [
                "lora_unet_blocks_0_self_attn_q_proj.lokr_w1",
                "lora_unet_blocks_1_mlp_layer1.lokr_w2",
            ],
            2,
        ),
        (["lora_unet_double_blocks_0_img_attn_qkv.hada_w1_a"], 0),
        (["lora_unet_blocks_0_self_attn_q_proj.dora_scale"], 1),
        (["diffusion_model.blocks.0.self_attn.q_proj.lora_magnitude_vector"], 1),
        (["diffusion_model.blocks.0.self_attn.q_proj.diff", "diffusion_model.nothing.diff"], 1),
        (["lora_te_layers_0_mlp_down_proj.hada_w1_a"], 1),
    ],
)
def test_variants_are_counted_by_module_name(
    tmp_path: Path, keys: list[str], expected: int
) -> None:
    assert _count(_write(tmp_path / "v.safetensors", keys)) == expected


def test_mixed_formats_are_counted_without_raising(tmp_path: Path) -> None:
    mixed = _write(
        tmp_path / "m.safetensors",
        [
            "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
            "diffusion_model.blocks.0.self_attn.k_proj.lora_A.weight",
        ],
    )
    assert _count(mixed) == 2


def test_the_same_module_with_several_keys_counts_once(tmp_path: Path) -> None:
    keys = [
        "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
        "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight",
        "lora_unet_blocks_0_self_attn_q_proj.alpha",
    ]
    assert _count(_write(tmp_path / "s.safetensors", keys)) == 1
