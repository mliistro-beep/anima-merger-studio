"""The generator, run with the REAL dims, must reproduce the layout of the real files."""

from pathlib import Path

import pytest

from anima_merger.core.io import SafetensorsHeader, read_header
from tests.synthetic import (
    PREFIX_AESTHETIC,
    PREFIX_BASE,
    REAL_DIMS,
    Layout,
    checkpoint_layout,
    lora_layout,
)

pytestmark = pytest.mark.integration

ANIMA_MARKER = "llm_adapter.blocks.0.cross_attn.q_proj.weight"
PREFIXES = (PREFIX_BASE, PREFIX_AESTHETIC)
SUPPORTED_BLOCKS = (28, 40)
MAX_FILE_BYTES = 40 * 1024**3


def all_files(dirs: tuple[Path, ...]) -> list[Path]:
    return sorted({p for d in dirs for p in d.rglob("*.safetensors") if p.is_file()})


def shapes(header: SafetensorsHeader) -> Layout:
    return {name: info.shape for name, info in header.tensors.items()}


def explain(real: Layout, generated: Layout) -> str:
    missing = sorted(set(real) - set(generated))[:5]
    extra = sorted(set(generated) - set(real))[:5]
    wrong = [k for k in real if k in generated and real[k] != generated[k]][:5]
    return f"missing in generated {missing}, extra in generated {extra}, different shapes {wrong}"


def count_blocks(header: SafetensorsHeader, prefix: str) -> int:
    indices = {
        int(name[len(prefix) + len("blocks.") :].split(".", 1)[0])
        for name in header.tensors
        if name.startswith(prefix + "blocks.")
    }
    return len(indices)


def test_checkpoints_match_the_generator(real_models_dirs: tuple[Path, ...]) -> None:
    compared: list[str] = []
    for path in all_files(real_models_dirs):
        if path.stat().st_size < 1024**3:
            continue  # an Anima checkpoint is several GB: skip small files before parsing
        header = read_header(path)
        prefix = next((p for p in PREFIXES if p + ANIMA_MARKER in header.tensors), None)
        if prefix is None:
            continue
        blocks = count_blocks(header, prefix)
        if blocks not in SUPPORTED_BLOCKS:
            continue
        real = shapes(header)
        generated = checkpoint_layout(blocks, prefix, REAL_DIMS)
        assert real == generated, f"{path}: {explain(real, generated)}"
        compared.append(f"{path.name} ({blocks} blocks, {prefix})")
    assert compared, "no Anima checkpoint with 28 or 40 blocks found"


def lora_candidates(dirs: tuple[Path, ...]) -> list[SafetensorsHeader]:
    headers: list[SafetensorsHeader] = []
    for path in all_files(dirs):
        if path.stat().st_size > 2 * 1024**3:
            continue  # LoRAs are small; checkpoints are skipped without parsing
        headers.append(read_header(path))
    return headers


def rank_of(header: SafetensorsHeader, key: str) -> int:
    return header.tensors[key].shape[0]


def module_names(header: SafetensorsHeader, suffix: str) -> list[str]:
    return [k for k in header.tensors if k.endswith(suffix)]


def find_kohya(
    headers: list[SafetensorsHeader], modules: int, text_encoder: bool = False
) -> SafetensorsHeader | None:
    for header in headers:
        down = module_names(header, ".lora_down.weight")
        if len(down) != modules or not all(k.startswith("lora_") for k in header.tensors):
            continue
        if text_encoder != any(k.startswith("lora_te_") for k in down):
            continue
        return header
    return None


def find_peft(headers: list[SafetensorsHeader], modules: int) -> SafetensorsHeader | None:
    for header in headers:
        names = module_names(header, ".lora_A.weight")
        if len(names) == modules and all(k.startswith("diffusion_model.") for k in header.tensors):
            return header
    return None


def check_lora(header: SafetensorsHeader, layout_args: dict[str, object]) -> None:
    probe = next(k for k in header.tensors if k.endswith(("lora_down.weight", "lora_A.weight")))
    rank = rank_of(header, probe)
    generated = lora_layout(28, dims=REAL_DIMS, rank=rank, **layout_args)  # type: ignore[arg-type]
    real = shapes(header)
    assert real == generated, f"{header.path}: {explain(real, generated)}"


def test_kohya_standard_matches_the_generator(real_models_dirs: tuple[Path, ...]) -> None:
    header = find_kohya(lora_candidates(real_models_dirs), 280)
    if header is None:
        pytest.skip("no kohya LoRA with 280 modules found")
    check_lora(header, {"fmt": "kohya", "modules": "standard"})


def test_kohya_with_adaln_matches_the_generator(real_models_dirs: tuple[Path, ...]) -> None:
    header = find_kohya(lora_candidates(real_models_dirs), 448)
    if header is None:
        pytest.skip("no kohya LoRA with 448 modules found")
    check_lora(header, {"fmt": "kohya", "modules": "with_adaln"})


def test_peft_matches_the_generator(real_models_dirs: tuple[Path, ...]) -> None:
    headers = lora_candidates(real_models_dirs)
    for modules, count in (("standard", 280), ("with_adaln", 448)):
        header = find_peft(headers, count)
        if header is not None:
            check_lora(header, {"fmt": "peft", "modules": modules})
            return
    pytest.skip("no PEFT LoRA with 280 or 448 modules found")


def test_text_encoder_modules_match_the_generator(real_models_dirs: tuple[Path, ...]) -> None:
    header = find_kohya(lora_candidates(real_models_dirs), 476, text_encoder=True)
    if header is None:
        pytest.skip("no kohya LoRA with a text encoder part found")
    check_lora(header, {"fmt": "kohya", "modules": "standard", "text_encoder": True})
