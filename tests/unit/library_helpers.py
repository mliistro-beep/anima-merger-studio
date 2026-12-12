"""Tiny LoRA files with the real Anima key layout, for the Library tests."""

import json
from collections.abc import Mapping
from pathlib import Path

from tests.synthetic.writers import write_lora


def training_metadata(name: str, epoch: int, **extra: str) -> dict[str, str]:
    return {
        "ss_output_name": name,
        "ss_epoch": str(epoch),
        "ss_steps": str(epoch * 100),
        "ss_tag_frequency": json.dumps(
            {"10_" + name: {name: 20, "1girl": 20, "smile": 7}, "2_extra": {"smile": 3}}
        ),
        "ss_dataset_dirs": json.dumps(
            {"10_" + name: {"n_repeats": 10, "img_count": 20}, "2_extra": {"n_repeats": 2}}
        ),
        "ss_optimizer": "AdamW8bit",
        "modelspec.title": name.upper(),
        **extra,
    }


def make_epoch(
    folder: Path,
    name: str,
    epoch: int,
    *,
    final: bool = False,
    metadata: Mapping[str, str] | None = None,
    rank: int = 4,
    seed: int = 0,
) -> Path:
    """`<name>-0000NN.safetensors`, or `<name>.safetensors` for the final epoch."""
    folder.mkdir(parents=True, exist_ok=True)
    file_name = f"{name}.safetensors" if final else f"{name}-{epoch:06d}.safetensors"
    return write_lora(
        folder / file_name,
        blocks=28,
        rank=rank,
        alpha=rank / 2,
        values="random",
        seed=seed or epoch,
        metadata=training_metadata(name, epoch) | dict(metadata or {}),
    )
