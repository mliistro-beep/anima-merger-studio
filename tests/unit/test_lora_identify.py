"""identify_lora: the one place that decides what a LoRA file is (headers and alphas only)."""

from pathlib import Path

import pytest

from anima_merger.core.arch import GenerationSpec
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.lora_format import (
    BeyondSupportedLora,
    IdentifiedLora,
    InvalidLoraAlpha,
    LoraBlockOutOfRange,
    LoraKeyMismatch,
    MixedLoraFormats,
    NotAnimaLora,
    RejectedLora,
    UnsupportedLoraType,
    identify_lora,
)
from tests.st_files import write_safetensors
from tests.synthetic import lora_layout, write_lora
from tests.unit.lora_helpers import header_from

NAME = "lora.safetensors"
IDENTIFY = "anima_merger.core.lora_format.identify"


def _identify(path: Path) -> object:
    return identify_lora(read_header(path))


def _foreign(tmp_path: Path, keys: list[str]) -> object:
    return _identify(write_safetensors(tmp_path / NAME, {key: ("F16", (2, 2)) for key in keys}))


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_a_28_block_lora_is_identified_in_the_base_generation(tmp_path: Path, fmt: str) -> None:
    path = write_lora(tmp_path / NAME, blocks=28, fmt=fmt)  # type: ignore[arg-type]
    verdict = _identify(path)
    assert isinstance(verdict, IdentifiedLora)
    assert verdict.generation.blocks == 28
    assert verdict.parsed.file_format == fmt
    assert verdict.parsed.path == path.absolute()


@pytest.mark.parametrize("blocks", [40, 52])
def test_a_lora_with_blocks_past_28_is_identified_in_the_smallest_generation(
    tmp_path: Path, blocks: int
) -> None:
    verdict = _identify(write_lora(tmp_path / NAME, blocks=blocks))
    assert isinstance(verdict, IdentifiedLora)
    assert verdict.generation.blocks == blocks
    assert verdict.parsed.modules


def test_a_lora_beyond_every_generation_has_no_generation_and_a_clear_message(
    tmp_path: Path,
) -> None:
    verdict = _identify(write_lora(tmp_path / NAME, blocks=60))
    assert isinstance(verdict, BeyondSupportedLora)
    assert verdict.generation is None
    assert isinstance(verdict.error, LoraBlockOutOfRange)
    assert verdict.error.highest_block == 59
    text = str(verdict.error)
    assert "block 59" in text and "Anima-3.8B" in text and "(0 to 51)" in text
    assert "probably not an Anima LoRA" in text and "largest known" in text


def test_a_lora_in_a_generation_this_version_cannot_use_keeps_the_parser_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unusable = GenerationSpec("anima-x", 64, "Anima-X", False)
    monkeypatch.setattr(f"{IDENTIFY}.generation_containing_block", lambda index: unusable)
    verdict = _identify(write_lora(tmp_path / NAME, blocks=60))
    assert isinstance(verdict, BeyondSupportedLora)
    assert verdict.generation is unusable
    assert "block 59" in str(verdict.error) and "largest known" not in str(verdict.error)


def test_a_flux_lora_is_not_anima(tmp_path: Path) -> None:
    verdict = _foreign(
        tmp_path,
        [
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight",
            "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight",
        ],
    )
    assert isinstance(verdict, NotAnimaLora)
    assert isinstance(verdict.error, LoraKeyMismatch)


def test_an_empty_file_is_not_anima(tmp_path: Path) -> None:
    verdict = _identify(write_safetensors(tmp_path / NAME, {}))
    assert isinstance(verdict, NotAnimaLora)
    assert isinstance(verdict.error, LoraKeyMismatch)


@pytest.mark.parametrize(
    ("keys", "error"),
    [
        (["lora_unet_double_blocks_0_x.hada_w1_a"], UnsupportedLoraType),
        (
            [
                "lora_unet_double_blocks_0_x.lora_down.weight",
                "diffusion_model.double_blocks.0.x.lora_A.weight",
            ],
            MixedLoraFormats,
        ),
    ],
)
def test_other_types_and_mixed_formats_without_anima_modules_are_not_anima(
    tmp_path: Path, keys: list[str], error: type[Exception]
) -> None:
    verdict = _foreign(tmp_path, keys)
    assert isinstance(verdict, NotAnimaLora)
    assert isinstance(verdict.error, error)


@pytest.mark.parametrize(
    ("keys", "error"),
    [
        (["lora_unet_blocks_0_self_attn_q_proj.hada_w1_a"], UnsupportedLoraType),
        (
            [
                "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
                "diffusion_model.blocks.0.self_attn.k_proj.lora_A.weight",
            ],
            MixedLoraFormats,
        ),
    ],
)
def test_other_types_and_mixed_formats_with_anima_modules_are_rejected(
    tmp_path: Path, keys: list[str], error: type[Exception]
) -> None:
    verdict = _foreign(tmp_path, keys)
    assert isinstance(verdict, RejectedLora)
    assert isinstance(verdict.error, error)


def test_a_damaged_pair_is_rejected(tmp_path: Path) -> None:
    shapes = dict(lora_layout(28))
    del shapes["lora_unet_blocks_2_mlp_layer1.lora_up.weight"]
    verdict = identify_lora(header_from(tmp_path / NAME, shapes))
    assert isinstance(verdict, RejectedLora)
    assert type(verdict.error).__name__ == "IncompleteLoraModule"


def test_a_bad_alpha_tensor_is_rejected(tmp_path: Path) -> None:
    shapes = dict(lora_layout(28))
    shapes["lora_unet_blocks_2_mlp_layer1.alpha"] = (3,)
    verdict = identify_lora(header_from(tmp_path / NAME, shapes))
    assert isinstance(verdict, RejectedLora)
    assert isinstance(verdict.error, InvalidLoraAlpha)


def test_a_bad_alpha_in_a_larger_generation_is_rejected_too(tmp_path: Path) -> None:
    shapes = dict(lora_layout(40))
    shapes["lora_unet_blocks_2_mlp_layer1.alpha"] = (3,)
    verdict = identify_lora(header_from(tmp_path / NAME, shapes))
    assert isinstance(verdict, RejectedLora)
    assert isinstance(verdict.error, InvalidLoraAlpha)


@pytest.mark.parametrize("error", [FileChanged(Path("/x")), PermissionError("denied")])
def test_a_file_that_changes_or_cannot_be_read_while_reading_alphas_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    path = write_lora(tmp_path / NAME, blocks=28)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise error

    monkeypatch.setattr(f"{IDENTIFY}.parse_lora", fail)
    verdict = _identify(path)
    assert isinstance(verdict, RejectedLora)
    assert verdict.error is error


def test_a_text_encoder_only_lora_is_identified_in_the_base_generation(tmp_path: Path) -> None:
    shapes = {k: v for k, v in lora_layout(28, text_encoder=True).items() if "lora_te_" in k}
    verdict = identify_lora(header_from(tmp_path / NAME, shapes))
    assert isinstance(verdict, IdentifiedLora)
    assert verdict.generation.blocks == 28 and not verdict.parsed.modules


def test_the_verdicts_are_immutable(tmp_path: Path) -> None:
    verdict = _identify(write_lora(tmp_path / NAME, blocks=28))
    assert isinstance(verdict, IdentifiedLora)
    with pytest.raises(AttributeError):
        verdict.generation = verdict.generation  # type: ignore[misc]


def test_a_memory_error_is_not_turned_into_a_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_lora(tmp_path / NAME, blocks=28)

    def out_of_memory(*args: object, **kwargs: object) -> None:
        raise MemoryError

    monkeypatch.setattr(f"{IDENTIFY}.parse_lora", out_of_memory)
    with pytest.raises(MemoryError):
        _identify(path)
