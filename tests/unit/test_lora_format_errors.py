"""parse_lora refuses what is not a plain LoRA of this architecture, with a useful message."""

import math
import struct
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import SafetensorsHeaderError, TensorInfo, read_header
from anima_merger.core.lora_format import (
    IncompleteLoraModule,
    InvalidLoraAlpha,
    LoraBlockOutOfRange,
    LoraFormatError,
    LoraKeyMismatch,
    LoraShapeMismatch,
    MixedLoraFormats,
    UnsupportedLoraType,
    parse_lora,
)
from anima_merger.core.lora_format.shapes import module_rank
from tests.st_files import write_safetensors
from tests.synthetic import write_lora
from tests.unit.lora_helpers import FILE_NAME, Shapes, altered, header_from, lora_shapes

PROFILE = build_profile(GENERATIONS[28])
Q = "blocks.0.self_attn.q_proj"
KQ = "lora_unet_blocks_0_self_attn_q_proj"
PQ = "diffusion_model.blocks.0.self_attn.q_proj"


def fail(
    tmp_path: Path,
    error: type[LoraFormatError],
    alter: Callable[[Shapes], None] | None = None,
    **kwargs: Any,
) -> str:
    """Parse a tiny altered LoRA, expect `error`, check what every message must have."""
    header = altered(tmp_path, alter or (lambda shapes: None), **kwargs)
    with pytest.raises(error) as caught:
        parse_lora(header, PROFILE)
    message = str(caught.value)
    assert isinstance(caught.value, ValueError)
    assert message.startswith(repr(str(tmp_path / FILE_NAME)) + ": ")
    assert len(message) < 900
    return message


def test_unknown_keys_of_both_formats(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["foo.lora_down.weight"] = (2, 8)
        shapes[f"{KQ}.lora_extra.weight"] = (2, 2)
        shapes["lora_unet_blocks_0_bogus.lora_down.weight"] = (2, 8)
        shapes["lora_unet_blocks_0_self_attn_q_proj"] = (2, 2)

    message = fail(tmp_path, LoraKeyMismatch, alter)
    assert "4 keys" in message
    assert "foo.lora_down.weight" in message
    assert "Use a LoRA made for Anima" in message


@pytest.mark.parametrize(
    "key",
    [
        "transformer.blocks.0.self_attn.q_proj.lora_A.weight",
        f"{PQ}.lora_C.weight",
        "diffusion_model.blocks.0.nope.lora_A.weight",
    ],
)
def test_unknown_peft_keys(tmp_path: Path, key: str) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[key] = (2, 8)

    message = fail(tmp_path, LoraKeyMismatch, alter, fmt="peft")
    assert "1 key" in message


def test_a_very_long_unknown_key_is_shortened(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["x" * 5000] = (1,)

    message = fail(tmp_path, LoraKeyMismatch, alter)
    assert "..." in message


def test_a_file_without_tensors(tmp_path: Path) -> None:
    with pytest.raises(LoraKeyMismatch, match="no tensors"):
        parse_lora(header_from(tmp_path / FILE_NAME, {}), PROFILE)


def test_a_checkpoint_is_not_a_lora(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["net.blocks.0.self_attn.q_proj.weight"] = (8, 8)

    assert "net.blocks.0" in fail(tmp_path, LoraKeyMismatch, alter)


def test_an_adapter_block_beyond_the_range_is_a_plain_mismatch(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_unet_llm_adapter_blocks_30_mlp_0.lora_down.weight"] = (2, 5)

    fail(tmp_path, LoraKeyMismatch, alter)


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_block_beyond_the_profile(tmp_path: Path, fmt: str) -> None:
    path = write_lora(tmp_path / FILE_NAME, blocks=30, fmt=fmt)  # type: ignore[arg-type]
    with pytest.raises(LoraBlockOutOfRange) as caught:
        parse_lora(read_header(path), PROFILE)
    message = str(caught.value)
    assert message.startswith(repr(str(path)) + ": ")
    assert "block 29" in message
    assert "28 blocks" in message
    assert "(0 to 27)" in message
    assert "Use a LoRA made for this generation" in message
    assert "Wait for the support" not in message and "will come" not in message
    assert caught.value.highest_block == 29


def test_the_highest_block_is_the_largest_index_found(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_unet_blocks_28_mlp_layer1.lora_down.weight"] = (2, 8)
        shapes["lora_unet_blocks_45_mlp_layer1.lora_down.weight"] = (2, 8)

    header = altered(tmp_path, alter)
    with pytest.raises(LoraBlockOutOfRange) as caught:
        parse_lora(header, PROFILE)
    assert caught.value.highest_block == 45


def test_a_block_index_in_a_name_of_another_model_is_a_plain_mismatch(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_unet_single_blocks_30_linear1.lora_down.weight"] = (2, 8)

    fail(tmp_path, LoraKeyMismatch, alter)


def test_one_block_beyond_the_profile_among_valid_modules(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_unet_blocks_28_mlp_layer1.lora_down.weight"] = (2, 8)

    assert "block 28" in fail(tmp_path, LoraBlockOutOfRange, alter)


def test_kohya_and_peft_keys_in_one_file(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{PQ}.lora_A.weight"] = (2, 8)

    message = fail(tmp_path, MixedLoraFormats, alter)
    assert "kohya" in message
    assert "PEFT" in message


def test_text_encoder_keys_also_make_a_kohya_file_mixed_with_peft(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_te_layers_0_mlp_up_proj.lora_down.weight"] = (2, 15)

    fail(tmp_path, MixedLoraFormats, alter, fmt="peft")


@pytest.mark.parametrize(
    ("fmt", "gone"),
    [
        ("kohya", f"{KQ}.lora_up.weight"),
        ("kohya", f"{KQ}.lora_down.weight"),
        ("peft", f"{PQ}.lora_B.weight"),
        ("peft", f"{PQ}.lora_A.weight"),
    ],
)
def test_half_a_pair(tmp_path: Path, fmt: str, gone: str) -> None:
    def alter(shapes: Shapes) -> None:
        del shapes[gone]

    message = fail(tmp_path, IncompleteLoraModule, alter, fmt=fmt)
    assert "1 module" in message
    assert Q in message
    assert "damaged" in message


def test_an_alpha_tensor_alone(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_unet_blocks_0_mlp_layer1.alpha"] = ()
        del shapes["lora_unet_blocks_0_mlp_layer1.lora_down.weight"]
        del shapes["lora_unet_blocks_0_mlp_layer1.lora_up.weight"]

    assert "blocks.0.mlp.layer1" in fail(tmp_path, IncompleteLoraModule, alter)


def test_a_peft_alpha_tensor_alone(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{PQ}.alpha"] = ()
        del shapes[f"{PQ}.lora_A.weight"]
        del shapes[f"{PQ}.lora_B.weight"]

    assert Q in fail(tmp_path, IncompleteLoraModule, alter, fmt="peft")


def test_rank_differs_between_down_and_up(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{KQ}.lora_up.weight"] = (8, 3)

    message = fail(tmp_path, LoraShapeMismatch, alter, rank=2)
    assert Q in message
    assert "rank 2" in message
    assert "rank 3" in message


@pytest.mark.parametrize("down", [(2,), (2, 8, 1, 1), (0, 8)])
def test_not_a_plain_matrix_or_rank_zero(tmp_path: Path, down: tuple[int, ...]) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{KQ}.lora_down.weight"] = down

    assert Q in fail(tmp_path, LoraShapeMismatch, alter)


def test_rank_zero_file(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{KQ}.lora_down.weight"] = (0, 8)
        shapes[f"{KQ}.lora_up.weight"] = (8, 0)

    assert "rank 0" in fail(tmp_path, LoraShapeMismatch, alter)


def test_a_module_that_does_not_fit_the_hidden_width_of_the_others(tmp_path: Path) -> None:
    key = "lora_unet_blocks_5_self_attn_q_proj.lora_up.weight"

    def alter(shapes: Shapes) -> None:
        shapes[key] = (9, 2)

    message = fail(tmp_path, LoraShapeMismatch, alter)
    assert "blocks.5.self_attn.q_proj" in message
    assert "hidden width" in message
    assert "8" in message
    assert "9" in message
    assert "made for a different model" in message


def test_input_width_that_does_not_fit_the_text_width(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes["lora_unet_blocks_2_cross_attn_k_proj.lora_down.weight"] = (2, 6)

    message = fail(tmp_path, LoraShapeMismatch, alter)
    assert "blocks.2.cross_attn.k_proj" in message
    assert "text width" in message


def test_a_size_that_the_factor_cannot_divide(tmp_path: Path) -> None:
    only = "blocks_0_adaln_modulation_mlp_2"

    def alter(shapes: Shapes) -> None:
        for key in [k for k in shapes if only not in k]:
            del shapes[key]
        shapes[f"lora_unet_{only}.lora_up.weight"] = (10, 2)

    message = fail(tmp_path, LoraShapeMismatch, alter, modules="with_adaln")
    assert "hidden width" in message
    assert "3 times" in message


def test_a_size_that_the_factor_divides_is_accepted(tmp_path: Path) -> None:
    only = "blocks_0_adaln_modulation_mlp_2"

    def alter(shapes: Shapes) -> None:
        for key in [k for k in shapes if only not in k]:
            del shapes[key]
        shapes[f"lora_unet_{only}.lora_up.weight"] = (12, 2)

    header = altered(tmp_path, alter, modules="with_adaln")
    assert dict(parse_lora(header, PROFILE).sizes) == {"C": 4, "A": 3}


@pytest.mark.parametrize(
    ("marker", "name"),
    [
        ("hada_w1_a", "LoHa"),
        ("lokr_w1", "LoKr"),
        ("dora_scale", "DoRA"),
        ("oft_diag", "OFT"),
        ("lora_magnitude_vector", "DoRA"),
        ("lora_mid.weight", "LoCon"),
        ("diff", "full-weight"),
        ("diff_b", "full-weight"),
    ],
)
def test_other_lora_types(tmp_path: Path, marker: str, name: str) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{KQ}.{marker}"] = (2, 2)

    message = fail(tmp_path, UnsupportedLoraType, alter)
    assert name in message
    assert "Only plain LoRA" in message


def test_other_lora_types_in_a_peft_file_come_before_other_problems(tmp_path: Path) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{PQ}.hada_w1_a"] = (2, 2)
        shapes[f"{PQ}.lokr_w1"] = (2, 2)
        shapes["whatever"] = (1,)

    message = fail(tmp_path, UnsupportedLoraType, alter, fmt="peft")
    assert "LoHa" in message
    assert "LoKr" in message


def alpha_error(tmp_path: Path, **kwargs: Any) -> tuple[Path, str]:
    path = write_lora(tmp_path / FILE_NAME, blocks=28, **kwargs)
    with pytest.raises(InvalidLoraAlpha) as caught:
        parse_lora(read_header(path), PROFILE)
    message = str(caught.value)
    assert message.startswith(repr(str(path)) + ": ")
    assert message.count(str(path)) == 1
    assert len(message) < 500
    return path, message


def test_negative_alpha_tensor(tmp_path: Path) -> None:
    _, message = alpha_error(tmp_path, alpha=-1)
    assert "negative" in message


def test_alpha_above_the_cap_is_refused_and_the_cap_itself_is_not(tmp_path: Path) -> None:
    _, message = alpha_error(tmp_path, alpha=1_000_001, alpha_dtype="F32")
    assert "1000001" in message
    assert "1000000" in message
    assert "damaged" in message
    path = write_lora(tmp_path / "ok.safetensors", blocks=28, alpha=1_000_000, alpha_dtype="F32")
    assert {m.alpha for m in parse_lora(read_header(path), PROFILE).modules} == {1_000_000.0}


@pytest.mark.parametrize(
    ("dtype", "raw"),
    [("F32", struct.pack("<f", math.nan)), ("F64", struct.pack("<d", math.inf))],
)
def test_alpha_tensor_that_is_not_finite(tmp_path: Path, dtype: str, raw: bytes) -> None:
    shapes = {k: ("BF16", s) for k, s in lora_shapes(28).items()}
    shapes[f"{KQ}.alpha"] = (dtype, ())
    path = write_safetensors(tmp_path / FILE_NAME, shapes, data={f"{KQ}.alpha": raw})
    with pytest.raises(InvalidLoraAlpha) as caught:
        parse_lora(read_header(path), PROFILE)
    message = str(caught.value)
    assert "not a finite number" in message
    assert message.count(str(path)) == 1


def test_alpha_tensor_that_cannot_be_read_names_the_path_and_the_advice_once(
    tmp_path: Path,
) -> None:
    def alter(shapes: Shapes) -> None:
        shapes[f"{KQ}.alpha"] = (2,)

    message = fail(tmp_path, InvalidLoraAlpha, alter)
    assert f"{KQ}.alpha" in message
    assert "more than a single value" in message
    assert message.count(str(tmp_path / FILE_NAME)) == 1
    assert message.count("Download or save it again") == 1
    assert message.count("damaged") == 1


def test_a_file_that_changes_while_it_is_read_is_not_an_alpha_error(tmp_path: Path) -> None:
    path = write_lora(tmp_path / FILE_NAME, blocks=28)
    header = read_header(path)
    path.write_bytes(path.read_bytes()[:-2])
    with pytest.raises(SafetensorsHeaderError, match="changed while it was being read") as caught:
        parse_lora(header, PROFILE)
    assert not isinstance(caught.value, LoraFormatError)


def test_a_key_of_100_kb_is_shortened_in_a_shape_message() -> None:
    long_name = "k" * 100_000
    target = PROFILE.lora_targets[Q]
    bad = TensorInfo(long_name, "F32", (2,), (0, 8))
    good = TensorInfo("up", "F32", (8, 2), (8, 72))
    with pytest.raises(LoraShapeMismatch) as caught:
        module_rank(Path("/x.safetensors"), target, bad, good)
    assert len(str(caught.value)) < 500
    assert "..." in str(caught.value)


@pytest.mark.parametrize("side", ["up", "down"])
def test_a_width_of_zero_is_refused(tmp_path: Path, side: str) -> None:
    def alter(shapes: Shapes) -> None:
        if side == "up":
            shapes[f"{KQ}.lora_up.weight"] = (0, 2)
        else:
            shapes[f"{KQ}.lora_down.weight"] = (2, 0)

    message = fail(tmp_path, LoraShapeMismatch, alter, rank=2)
    assert "width 0" in message
    assert Q in message


def test_every_error_is_a_lora_format_error() -> None:
    for error in (
        LoraKeyMismatch,
        MixedLoraFormats,
        IncompleteLoraModule,
        LoraShapeMismatch,
        LoraBlockOutOfRange,
        UnsupportedLoraType,
        InvalidLoraAlpha,
    ):
        assert issubclass(error, LoraFormatError)


def test_a_file_with_no_lora_key_at_all(tmp_path: Path) -> None:
    header = header_from(tmp_path / FILE_NAME, {"net.blocks.0.self_attn.q_proj.weight": (8, 8)})
    with pytest.raises(LoraKeyMismatch, match="1 key that matches no module"):
        parse_lora(header, PROFILE)
