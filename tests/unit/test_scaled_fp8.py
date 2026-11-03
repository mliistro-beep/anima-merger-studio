"""M1.4 review item 1: detection of ComfyUI fp8 scaled files, and the truth in inspect/blockmap."""

from pathlib import Path

import pytest

from anima_merger.core.blockmap import block_map_paths
from anima_merger.core.inspect import FileKind, inspect_file
from anima_merger.core.io import SafetensorsHeader, ScaledFp8File, is_scaled_fp8, read_header
from anima_merger.core.io_tensor_data import open_tensors
from tests.st_files import write_safetensors
from tests.synthetic import checkpoint_layout, lora_layout
from tests.unit.inspect_helpers import te_shapes

KEYS = [
    "scaled_fp8",
    "model.diffusion_model.scaled_fp8",
    "net.blocks.0.mlp.layer1.scale_weight",
    "net.blocks.0.mlp.layer1.scale_input",
    "net.blocks.0.mlp.layer1.weight_scale",
    "net.blocks.0.mlp.layer1.weight_scale_2",
    "net.blocks.0.mlp.layer1.input_scale",
    "net.blocks.0.mlp.layer1.comfy_quant",
]


def header_with(path: Path, tensors: dict[str, tuple[str, tuple[int, ...]]]) -> SafetensorsHeader:
    write_safetensors(path, tensors)
    return read_header(path)


@pytest.mark.parametrize("key", KEYS)
def test_every_known_scale_key_marks_the_file_and_open_tensors_refuses_it(
    tmp_path: Path, key: str
) -> None:
    header = header_with(tmp_path / "a.safetensors", {"w": ("F8_E4M3", (2,)), key: ("U8", (3,))})
    assert is_scaled_fp8(header)
    with pytest.raises(ScaledFp8File), open_tensors(header):
        pass


@pytest.mark.parametrize("dtype", ["F8_E4M3", "F8_E5M2"])
def test_an_fp8_weight_with_a_sibling_of_any_other_name_is_refused(
    tmp_path: Path, dtype: str
) -> None:
    tensors = {"a.b.weight": (dtype, (2, 2)), "a.b.zzz": ("F32", (1,))}
    header = header_with(tmp_path / "a.safetensors", tensors)
    assert is_scaled_fp8(header)
    with pytest.raises(ScaledFp8File), open_tensors(header):
        pass


@pytest.mark.parametrize(
    "tensors",
    [
        {"a.b.weight": ("F8_E4M3", (2, 2)), "a.b.bias": ("F8_E4M3", (2,))},
        {"a.b.weight": ("F32", (2, 2)), "a.b.zzz": ("F32", (1,))},  # not fp8
        {"a.b.weight": ("F8_E4M3", (2, 2)), "a.c.zzz": ("F32", (1,))},  # not a sibling
        {"a.b.weight": ("F8_E4M3", (2, 2)), "a.b.weight.zzz": ("F32", (1,))},  # deeper name
        {"weight": ("F8_E4M3", (2,)), "bias": ("F32", (1,))},
    ],
)
def test_the_structural_rule_has_no_false_positive_on_these(
    tmp_path: Path, tensors: dict[str, tuple[str, tuple[int, ...]]]
) -> None:
    assert not is_scaled_fp8(header_with(tmp_path / "a.safetensors", tensors))


@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_no_false_positive_on_the_checkpoint_layouts_in_fp8(tmp_path: Path, blocks: int) -> None:
    layout = checkpoint_layout(blocks)
    tensors = {k: ("F8_E4M3", s) for k, s in layout.items()}
    assert not is_scaled_fp8(header_with(tmp_path / "a.safetensors", tensors))


@pytest.mark.parametrize("blocks", [28, 40, 52])
@pytest.mark.parametrize("fmt", ["kohya", "peft"])
@pytest.mark.parametrize("modules", ["standard", "with_adaln"])
def test_no_false_positive_on_the_lora_layouts_in_fp8(
    tmp_path: Path, blocks: int, fmt: str, modules: str
) -> None:
    layout = lora_layout(blocks, fmt=fmt, modules=modules)  # type: ignore[arg-type]
    tensors = {k: ("F8_E4M3", s) for k, s in layout.items()}
    assert not is_scaled_fp8(header_with(tmp_path / "a.safetensors", tensors))


def test_no_false_positive_on_a_lora_with_a_text_encoder_or_the_text_encoder(
    tmp_path: Path,
) -> None:
    layout = lora_layout(28, text_encoder=True)
    tensors = {k: ("F8_E4M3", s) for k, s in layout.items()}
    assert not is_scaled_fp8(header_with(tmp_path / "a.safetensors", tensors))
    te = {k: ("F8_E4M3", s) for k, s in te_shapes().items()}
    assert not is_scaled_fp8(header_with(tmp_path / "b.safetensors", te))


# --- inspect and blockmap tell the truth ---------------------------------------------------


def scaled_checkpoint(path: Path) -> Path:
    tensors = {k: ("F8_E4M3", s) for k, s in checkpoint_layout(28).items()}
    tensors["net.blocks.0.mlp.layer1.weight_scale"] = ("F32", ())
    tensors["net.blocks.0.mlp.layer1.comfy_quant"] = ("U8", (4,))
    return write_safetensors(path, tensors)


def scaled_lora(path: Path) -> Path:
    tensors = {k: ("BF16", s) for k, s in lora_layout(28).items()}
    tensors["blocks.0.mlp.layer1.scale_weight"] = ("F32", ())
    return write_safetensors(path, tensors)


def test_inspect_says_fp8_scaled_for_an_anima_checkpoint_it_rejects(tmp_path: Path) -> None:
    report = inspect_file(scaled_checkpoint(tmp_path / "c.safetensors"))
    assert report.kind is FileKind.CHECKPOINT_REJECTED
    assert report.error_type == "ScaledFp8File"
    assert "fp8 scaled" in (report.message or "")
    assert "Re-download" not in (report.message or "")


def test_inspect_says_fp8_scaled_for_an_anima_lora_it_rejects(tmp_path: Path) -> None:
    report = inspect_file(scaled_lora(tmp_path / "l.safetensors"))
    assert report.kind is FileKind.LORA_REJECTED
    assert report.error_type == "ScaledFp8File"
    assert "fp8 scaled" in (report.message or "")


def test_a_scaled_file_that_is_not_anima_stays_not_anima(tmp_path: Path) -> None:
    tensors = {
        "double_blocks.0.img_attn.qkv.weight": ("F8_E4M3", (4, 4)),
        "double_blocks.0.img_attn.qkv.scale_weight": ("F32", ()),
        "scaled_fp8": ("F8_E4M3", (0,)),
    }
    report = inspect_file(write_safetensors(tmp_path / "flux.safetensors", tensors))
    assert report.kind is FileKind.NOT_ANIMA
    assert report.group == "not-anima"
    assert report.error_type == "NotAnimaModel"
    assert "fp8 scaled" not in (report.message or "")


def test_blockmap_repeats_the_scaled_message_when_it_skips_the_files(tmp_path: Path) -> None:
    scaled_checkpoint(tmp_path / "c.safetensors")
    scaled_lora(tmp_path / "l.safetensors")
    result = block_map_paths([tmp_path])
    assert len(result.skipped) == 2
    assert all("fp8 scaled" in skipped.message for skipped in result.skipped)
