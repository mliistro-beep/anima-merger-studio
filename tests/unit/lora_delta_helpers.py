"""Helpers of the LoRA delta tests: a tiny checkpoint and tiny LoRAs with the real Anima keys."""

from pathlib import Path

from anima_merger.core.arch import AnimaModel, detect_anima
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_format import ParsedLora, parse_lora
from anima_merger.core.lora_format.model import LoraFileFormat
from anima_merger.core.weights import BlockWeights, Target
from tests.synthetic import PREFIX_BASE, ModuleSet, write_checkpoint, write_lora


def checkpoint(
    tmp_path: Path, blocks: int = 28, prefix: str = PREFIX_BASE
) -> tuple[SafetensorsHeader, AnimaModel]:
    path = write_checkpoint(tmp_path / f"ckpt{blocks}.safetensors", blocks=blocks, prefix=prefix)
    header = read_header(path)
    return header, detect_anima(header)


def lora(
    tmp_path: Path,
    model: AnimaModel,
    *,
    name: str = "lora",
    fmt: LoraFileFormat = "kohya",
    modules: ModuleSet = "standard",
    text_encoder: bool = False,
    seed: int = 1,
    lora_blocks: int | None = None,
    **kwargs: object,
) -> tuple[SafetensorsHeader, ParsedLora]:
    """A tiny LoRA with `lora_blocks` blocks (default: those of the model) parsed against it."""
    path = write_lora(
        tmp_path / f"{name}.safetensors",
        blocks=lora_blocks or model.block_count,
        fmt=fmt,
        modules=modules,
        text_encoder=text_encoder,
        values="random",
        seed=seed,
        **kwargs,  # type: ignore[arg-type]
    )
    header = read_header(path)
    return header, parse_lora(header, model.profile)


def source(
    header: SafetensorsHeader,
    parsed: ParsedLora,
    model: AnimaModel,
    strength: float = 1.0,
    weights: BlockWeights | None = None,
    source_blocks: int | None = None,
) -> LoraSource:
    return LoraSource.of(
        header,
        parsed,
        strength,
        BlockWeights(model.profile) if weights is None else weights,
        mapped_blocks=model.block_count,
        source_blocks=source_blocks,
    )


class CopyingWeights(BlockWeights):
    """Weights that say every tensor is copied: no real LoRA linear is, so this stands in."""

    def weight_for(self, target: Target) -> float | None:
        return None
