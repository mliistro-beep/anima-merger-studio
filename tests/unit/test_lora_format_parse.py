"""parse_lora understands plain LoRA files of the kohya and PEFT formats."""

import dataclasses
from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from anima_merger.core.lora_format import ParsedLora, parse_lora
from tests.synthetic import Dtype, write_lora
from tests.unit.lora_helpers import FILE_NAME, alpha_value, altered

PROFILE = build_profile(GENERATIONS[28])


def parse(tmp_path: Path, **kwargs: object) -> ParsedLora:
    path = write_lora(tmp_path / FILE_NAME, blocks=28, **kwargs)  # type: ignore[arg-type]
    return parse_lora(read_header(path), PROFILE)


def test_kohya_standard_module_set(tmp_path: Path) -> None:
    parsed = parse(tmp_path, rank=3, alpha=6)
    assert parsed.file_format == "kohya"
    assert parsed.path == tmp_path / FILE_NAME
    assert len(parsed.modules) == 28 * 10
    assert parsed.text_encoder_modules == ()
    assert dict(parsed.sizes) == {"C": 8, "T": 5}
    first = parsed.modules[0]
    assert first.target.module == "blocks.0.self_attn.q_proj"
    assert first.down_key == "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"
    assert first.up_key == "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight"
    assert first.alpha_key == "lora_unet_blocks_0_self_attn_q_proj.alpha"
    assert (first.rank, first.alpha, first.alpha_source) == (3, 6.0, "tensor")
    assert first.scale == 2.0


def test_kohya_with_adaln_modules_defines_the_adaln_size(tmp_path: Path) -> None:
    parsed = parse(tmp_path, modules="with_adaln")
    assert len(parsed.modules) == 448
    assert dict(parsed.sizes) == {"C": 8, "T": 5, "A": 3}


def test_modules_follow_the_profile_layout_order(tmp_path: Path) -> None:
    parsed = parse(tmp_path, modules="with_adaln")
    wanted = [m for m in PROFILE.lora_targets if m.startswith("blocks.")]
    assert [m.target.module for m in parsed.modules] == wanted
    assert all(m.target is PROFILE.lora_targets[m.target.module] for m in parsed.modules)


# Alpha follows ComfyUI (comfy/lora.py reads `<module>.alpha` when the file has it, else None;
# comfy/weight_adapter/lora.py scales by alpha / rank, or by 1.0 when there is no alpha). The
# `ss_network_alpha` of the metadata is never read by it, so it changes no value here.


@pytest.mark.parametrize("dtype", ["F32", "F16", "BF16"])
def test_alpha_tensor_in_each_dtype(tmp_path: Path, dtype: Dtype) -> None:
    parsed = parse(tmp_path, rank=4, alpha=0.5, alpha_dtype=dtype)
    assert {(m.alpha, m.alpha_source, m.scale) for m in parsed.modules} == {(0.5, "tensor", 0.125)}


def test_alpha_zero_is_kept_and_gives_scale_zero(tmp_path: Path) -> None:
    # ComfyUI uses the alpha it reads, 0 included: the LoRA then does nothing. It is not the rank.
    parsed = parse(tmp_path, rank=4, alpha=0)
    assert {(m.alpha, m.alpha_source, m.scale) for m in parsed.modules} == {(0.0, "tensor", 0.0)}


def test_alpha_above_the_rank_gives_a_scale_above_one(tmp_path: Path) -> None:
    parsed = parse(tmp_path, rank=2, alpha=8)
    assert {m.scale for m in parsed.modules} == {4.0}


def test_distinct_alpha_values_are_read_per_module(tmp_path: Path) -> None:
    parsed = parse_lora(altered(tmp_path, lambda shapes: None, rank=3), PROFILE)
    alphas = [m.alpha for m in parsed.modules]
    assert all(a > 0 for a in alphas)
    assert alphas == [alpha_value(n) for n in range(len(alphas))]
    assert len(set(alphas)) == 100
    assert {m.alpha_source for m in parsed.modules} == {"tensor"}


def test_kohya_module_without_alpha_tensor_uses_the_rank(tmp_path: Path) -> None:
    def drop_alpha(shapes: dict[str, tuple[int, ...]]) -> None:
        for key in [k for k in shapes if k.endswith(".alpha")]:
            del shapes[key]

    parsed = parse_lora(altered(tmp_path, drop_alpha, rank=3), PROFILE)
    assert {(m.alpha_key, m.alpha, m.alpha_source, m.scale) for m in parsed.modules} == {
        (None, 3.0, "rank", 1.0)
    }


def test_the_alpha_of_the_metadata_changes_no_value(tmp_path: Path) -> None:
    parsed = parse(tmp_path, rank=2, alpha=2, metadata={"ss_network_alpha": "garbage"})
    assert {(m.alpha, m.alpha_source) for m in parsed.modules} == {(2.0, "tensor")}


def test_peft_without_alpha_tensors_uses_the_rank_whatever_the_metadata_says(
    tmp_path: Path,
) -> None:
    # Real case: PEFT files with ss_network_alpha 16, rank 32 and no alpha tensor.
    parsed = parse(tmp_path, fmt="peft", modules="with_adaln", rank=4, alpha=16)
    assert parsed.file_format == "peft"
    assert len(parsed.modules) == 448
    first = parsed.modules[0]
    assert first.down_key == "diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight"
    assert first.up_key == "diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight"
    assert first.alpha_key is None
    assert {(m.rank, m.alpha, m.alpha_source, m.scale) for m in parsed.modules} == {
        (4, 4.0, "rank", 1.0)
    }
    assert dict(parsed.sizes) == {"C": 8, "T": 5, "A": 3}
    assert parsed.metadata_alpha == 16.0
    assert parsed.metadata_alpha_disagrees
    assert not parsed.metadata_alpha_unreadable


def test_peft_standard_modules(tmp_path: Path) -> None:
    parsed = parse(tmp_path, fmt="peft", rank=4)
    assert len(parsed.modules) == 280
    assert {(m.alpha, m.alpha_source, m.scale) for m in parsed.modules} == {(4.0, "rank", 1.0)}


def test_peft_alpha_tensors_are_accepted_and_used(tmp_path: Path) -> None:
    def add_alphas(shapes: dict[str, tuple[int, ...]]) -> None:
        for module in [k.removesuffix(".lora_A.weight") for k in shapes if "lora_A" in k]:
            shapes[f"{module}.alpha"] = ()

    parsed = parse_lora(altered(tmp_path, add_alphas, fmt="peft", rank=2), PROFILE)
    assert parsed.file_format == "peft"
    first = parsed.modules[0]
    assert first.alpha_key == "diffusion_model.blocks.0.self_attn.q_proj.alpha"
    assert {m.alpha_source for m in parsed.modules} == {"tensor"}
    assert first.alpha == alpha_value(0)
    assert first.scale == alpha_value(0) / 2


def test_metadata_alpha_is_none_when_the_file_has_none(tmp_path: Path) -> None:
    parsed = parse_lora(altered(tmp_path, lambda shapes: None, fmt="peft"), PROFILE)
    assert parsed.metadata_alpha is None
    assert not parsed.metadata_alpha_unreadable
    assert not parsed.metadata_alpha_disagrees


@pytest.mark.parametrize("fmt", ["kohya", "peft"])
def test_metadata_alpha_that_equals_the_alpha_applied_does_not_disagree(
    tmp_path: Path, fmt: str
) -> None:
    # kohya: alpha tensor 6 = metadata 6. PEFT: the rank 4 is applied and the metadata says 4.
    parsed = parse(tmp_path, fmt=fmt, rank=4, alpha=6 if fmt == "kohya" else 4)
    assert parsed.metadata_alpha == (6.0 if fmt == "kohya" else 4.0)
    assert not parsed.metadata_alpha_disagrees


def test_a_bf16_alpha_close_to_the_metadata_text_does_not_disagree(tmp_path: Path) -> None:
    parsed = parse(tmp_path, rank=4, alpha=0.1)  # 0.1 in BF16 is 0.10009765625
    assert parsed.metadata_alpha == 0.1
    assert not parsed.metadata_alpha_disagrees


def test_metadata_alpha_that_differs_from_the_tensors_disagrees(tmp_path: Path) -> None:
    parsed = parse(tmp_path, rank=4, alpha=6, metadata={"ss_network_alpha": "16"})
    assert parsed.metadata_alpha == 16.0
    assert parsed.metadata_alpha_disagrees


@pytest.mark.parametrize(("written", "disagrees"), [("16.1", False), ("16.5", True)])
def test_metadata_alpha_tolerance_is_one_percent(
    tmp_path: Path, written: str, disagrees: bool
) -> None:
    parsed = parse(tmp_path, rank=4, alpha=16, metadata={"ss_network_alpha": written})
    assert parsed.metadata_alpha_disagrees is disagrees


def test_one_module_with_another_alpha_is_enough_to_disagree(tmp_path: Path) -> None:
    # altered() writes distinct alphas 1, 2, ...: a metadata alpha of 1 matches only the first.
    parsed = parse_lora(
        altered(tmp_path, lambda shapes: None, metadata={"ss_network_alpha": "1"}), PROFILE
    )
    assert parsed.modules[0].alpha == 1.0
    assert parsed.metadata_alpha_disagrees


def test_the_text_encoder_modules_count_for_the_disagreement(tmp_path: Path) -> None:
    keep = ("lora_unet_blocks_0_self_attn_q_proj", "lora_te_layers_0_mlp_up_proj")

    def alter(shapes: dict[str, tuple[int, ...]]) -> None:
        for key in [k for k in shapes if not k.startswith(keep)]:
            del shapes[key]
        del shapes["lora_te_layers_0_mlp_up_proj.alpha"]  # its alpha is the rank, 3

    # The DiT module has alpha 1 and agrees with the metadata; the text encoder one applies 3.
    header = altered(tmp_path, alter, text_encoder=True, rank=3, metadata={"ss_network_alpha": "1"})
    parsed = parse_lora(header, PROFILE)
    assert [m.alpha for m in parsed.modules] == [1.0]
    assert [m.alpha for m in parsed.text_encoder_modules] == [3.0]
    assert parsed.metadata_alpha_disagrees


@pytest.mark.parametrize("text", ["garbage", "-1", "nan", "1e999", "", "9" * 100, "1_0", " 1"])
def test_unreadable_metadata_alpha_is_flagged_and_never_refuses_the_file(
    tmp_path: Path, text: str
) -> None:
    parsed = parse(tmp_path, fmt="peft", rank=4, metadata={"ss_network_alpha": text})
    assert parsed.metadata_alpha is None
    assert parsed.metadata_alpha_unreadable
    assert not parsed.metadata_alpha_disagrees
    assert {(m.alpha, m.alpha_source) for m in parsed.modules} == {(4.0, "rank")}


@pytest.mark.parametrize(
    ("text", "value"), [("16", 16.0), ("16.0", 16.0), ("1e1", 10.0), ("0.5", 0.5), ("2E-1", 0.2)]
)
def test_metadata_alpha_accepts_plain_ascii_decimals(
    tmp_path: Path, text: str, value: float
) -> None:
    parsed = parse(tmp_path, fmt="peft", metadata={"ss_network_alpha": text})
    assert parsed.metadata_alpha == value
    assert not parsed.metadata_alpha_unreadable


def test_a_lora_of_fewer_blocks_fits_a_larger_profile(tmp_path: Path) -> None:
    path = write_lora(tmp_path / FILE_NAME, blocks=28)
    parsed = parse_lora(read_header(path), build_profile(GENERATIONS[40]))
    assert len(parsed.modules) == 280


def test_parsed_lora_is_immutable(tmp_path: Path) -> None:
    parsed = parse(tmp_path)
    with pytest.raises(dataclasses.FrozenInstanceError):
        parsed.file_format = "peft"  # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        parsed.modules[0].rank = 9  # type: ignore[misc]
    with pytest.raises(TypeError):
        parsed.sizes["C"] = 1  # type: ignore[index]


def test_components_are_the_dit_components_the_modules_belong_to(tmp_path: Path) -> None:
    assert parse(tmp_path).components == {"self_attn", "cross_attn", "mlp"}
    assert parse(tmp_path, modules="with_adaln").components == {
        "self_attn",
        "cross_attn",
        "mlp",
        "adaln",
    }


def test_components_ignore_the_text_encoder_modules(tmp_path: Path) -> None:
    parsed = parse(tmp_path, text_encoder=True)
    assert parsed.text_encoder_modules
    assert parsed.components == {"self_attn", "cross_attn", "mlp"}


def test_a_file_changed_after_its_header_was_read_is_not_translated(tmp_path: Path) -> None:
    path = write_lora(tmp_path / FILE_NAME, blocks=28, rank=2, alpha=2)
    header = read_header(path)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(FileChanged, match="changed while it was being read"):
        parse_lora(header, PROFILE)
