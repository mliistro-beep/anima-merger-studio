"""parse_lora reads the text encoder part (lora_te_*) of kohya LoRAs like the DiT part."""

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    TextEncoderSpec,
    build_profile,
    build_text_encoder_profile,
)
from anima_merger.core.io import read_header
from anima_merger.core.lora_format import (
    IncompleteLoraModule,
    LoraFormatError,
    LoraKeyMismatch,
    LoraShapeMismatch,
    ParsedLora,
    parse_lora,
)
from tests.synthetic import write_lora
from tests.unit.lora_helpers import FILE_NAME, Shapes, altered

PROFILE = build_profile(GENERATIONS[28])
TINY_SIZES = {"E": 15, "Q": 17, "K": 18, "F": 19}
KU = "lora_te_layers_0_mlp_up_proj"


def keep_te(shapes: Shapes) -> None:
    for key in [k for k in shapes if not k.startswith("lora_te_")]:
        del shapes[key]


def fail(
    tmp_path: Path, error: type[LoraFormatError], alter: Callable[[Shapes], None], **kwargs: Any
) -> str:
    header = altered(tmp_path, alter, text_encoder=True, **kwargs)
    with pytest.raises(error) as caught:
        parse_lora(header, PROFILE)
    message = str(caught.value)
    assert message.startswith(repr(str(tmp_path / FILE_NAME)) + ": ")
    assert len(message) < 900
    return message


def parse_both(tmp_path: Path, **kwargs: object) -> ParsedLora:
    path = write_lora(tmp_path / FILE_NAME, blocks=28, text_encoder=True, **kwargs)  # type: ignore[arg-type]
    return parse_lora(read_header(path), PROFILE)


def test_a_kohya_file_with_a_dit_part_and_a_text_encoder_part(tmp_path: Path) -> None:
    parsed = parse_both(tmp_path, rank=3, alpha=6)
    assert parsed.file_format == "kohya"
    assert len(parsed.modules) == 280
    assert len(parsed.text_encoder_modules) == 196
    assert dict(parsed.sizes) == {"C": 8, "T": 5}
    assert dict(parsed.text_encoder_sizes) == TINY_SIZES
    first = parsed.text_encoder_modules[0]
    assert first.target.module == "model.layers.0.self_attn.q_proj"
    assert first.down_key == "lora_te_layers_0_self_attn_q_proj.lora_down.weight"
    assert first.up_key == "lora_te_layers_0_self_attn_q_proj.lora_up.weight"
    assert first.alpha_key == "lora_te_layers_0_self_attn_q_proj.alpha"
    assert (first.rank, first.alpha, first.alpha_source, first.scale) == (3, 6.0, "tensor", 2.0)


def test_text_encoder_modules_follow_the_layout_order(tmp_path: Path) -> None:
    parsed = parse_both(tmp_path)
    te = build_text_encoder_profile()
    assert [m.target.module for m in parsed.text_encoder_modules] == list(te.lora_targets)
    assert all(m.target is te.lora_targets[m.target.module] for m in parsed.text_encoder_modules)


def test_a_file_with_only_the_text_encoder_part(tmp_path: Path) -> None:
    parsed = parse_lora(altered(tmp_path, keep_te, text_encoder=True), PROFILE)
    assert parsed.file_format == "kohya"
    assert parsed.modules == ()
    assert len(parsed.text_encoder_modules) == 196
    assert dict(parsed.sizes) == {}
    assert dict(parsed.text_encoder_sizes) == TINY_SIZES


def test_a_dit_only_file_has_no_text_encoder_part(tmp_path: Path) -> None:
    path = write_lora(tmp_path / FILE_NAME, blocks=28)
    parsed = parse_lora(read_header(path), PROFILE)
    assert parsed.text_encoder_modules == ()
    assert dict(parsed.text_encoder_sizes) == {}


def test_text_encoder_alpha_zero_is_kept_and_gives_scale_zero(tmp_path: Path) -> None:
    path = write_lora(tmp_path / FILE_NAME, blocks=28, text_encoder=True, rank=4, alpha=0)
    parsed = parse_lora(read_header(path), PROFILE)
    modules = parsed.text_encoder_modules
    assert {(m.alpha, m.alpha_source, m.scale) for m in modules} == {(0.0, "tensor", 0.0)}


def test_text_encoder_module_without_alpha_tensor_uses_the_rank(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        keep_te(shapes)
        del shapes[f"{KU}.alpha"]

    parsed = parse_lora(altered(tmp_path, alter, text_encoder=True, rank=3), PROFILE)
    module = next(
        m for m in parsed.text_encoder_modules if m.target.module.endswith("0.mlp.up_proj")
    )
    assert (module.alpha_key, module.alpha, module.alpha_source) == (None, 3.0, "rank")


def test_a_lora_with_fewer_layers_fits(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        keep_te(shapes)
        for key in [k for k in shapes if k.startswith("lora_te_layers_2")]:
            del shapes[key]

    parsed = parse_lora(altered(tmp_path, alter, text_encoder=True), PROFILE)
    assert len(parsed.text_encoder_modules) == 196 - 7 * 9  # layer 2 and layers 20 to 27


def test_a_smaller_text_encoder_profile_can_be_given(tmp_path: Path) -> None:
    header = altered(tmp_path, keep_te, text_encoder=True)
    small = build_text_encoder_profile(TextEncoderSpec("tiny", "Tiny", 2))
    with pytest.raises(LoraKeyMismatch, match="Tiny"):
        parse_lora(header, PROFILE, small)


def test_the_text_encoder_part_is_immutable(tmp_path: Path) -> None:
    parsed = parse_both(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        parsed.text_encoder_modules = ()  # type: ignore[misc]
    with pytest.raises(TypeError):
        parsed.text_encoder_sizes["E"] = 1  # type: ignore[index]


@pytest.mark.parametrize(
    "key",
    [
        "lora_te_layers_30_mlp_up_proj.lora_down.weight",
        "lora_te1_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
        "lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight",
        "lora_te_layers_0_mlp_bogus.lora_down.weight",
        f"{KU}.lora_extra.weight",
        "lora_te_layers_0_mlp_up_proj",
    ],
)
def test_text_encoder_names_that_match_no_target(tmp_path: Path, key: str) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[key] = (2, 15)

    message = fail(tmp_path, LoraKeyMismatch, alter)
    assert "text encoder" in message
    assert "Qwen3 0.6B" in message
    assert "1 key" in message
    assert key in message
    assert "Use a LoRA" in message


def test_a_dit_mismatch_is_reported_before_the_text_encoder_one(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["foo.lora_down.weight"] = (2, 8)
        shapes["lora_te_layers_30_mlp_up_proj.lora_down.weight"] = (2, 15)

    assert "foo.lora_down.weight" in fail(tmp_path, LoraKeyMismatch, alter)


@pytest.mark.parametrize("gone", ["lora_up.weight", "lora_down.weight"])
def test_half_a_text_encoder_pair(tmp_path: Path, gone: str) -> None:
    def alter(shapes: Shapes) -> None:
        del shapes[f"{KU}.{gone}"]

    message = fail(tmp_path, IncompleteLoraModule, alter)
    assert "1 module" in message
    assert "model.layers.0.mlp.up_proj" in message
    assert "damaged" in message


def test_text_encoder_rank_mismatch(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{KU}.lora_up.weight"] = (19, 5)

    message = fail(tmp_path, LoraShapeMismatch, alter, rank=2)
    assert "model.layers.0.mlp.up_proj" in message
    assert "rank 5" in message


def test_text_encoder_width_that_does_not_fit_the_others(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_te_layers_5_mlp_down_proj.lora_up.weight"] = (16, 2)

    message = fail(tmp_path, LoraShapeMismatch, alter)
    assert "text encoder module model.layers.5.mlp.down_proj" in message
    assert "hidden width" in message
    assert "15" in message
    assert "16" in message
    assert "different text encoder" in message


def test_text_encoder_inner_width_that_does_not_fit(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_te_layers_5_self_attn_o_proj.lora_down.weight"] = (2, 20)

    message = fail(tmp_path, LoraShapeMismatch, alter)
    assert "query width" in message
    assert "17" in message
