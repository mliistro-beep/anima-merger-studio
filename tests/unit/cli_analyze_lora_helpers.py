"""Files for the tests of `analyze` on LoRAs: tiny LoRAs with real key layout and metadata."""

import json
from collections.abc import Mapping
from pathlib import Path

from tests.st_files import write_safetensors
from tests.synthetic import write_lora

RANK = 4


def tags_json() -> str:
    tags = {"acl": 20, "1girl": 20, "photo": 20, "smile": 12, "red hair": 7}
    tags |= {f"tag{n:02d}": 5 - n % 3 for n in range(25)}
    return json.dumps({"10_acl": tags, "2_extra": {"cat": 3, "dog": 1}})


def declared_metadata() -> dict[str, str]:
    """What a training tool would write: settings, tags, dataset folders, odd values."""
    return {
        "ss_output_name": "acl",
        "ss_optimizer": "AdamW8bit",
        "ss_learning_rate": "0.0001",
        "ss_epoch": "twelve",
        "ss_training_comment": "c" * 500,
        "ss_noise_offset": "0.05",
        "ss_sd_model_name": "anima-base.safetensors",
        "ss_training_started_at": "1735790645",
        "ss_training_finished_at": "1735794245",
        "ss_unknown_key": "1",
        "ss_other_unknown": "2",
        "ss_tag_frequency": tags_json(),
        "ss_dataset_dirs": json.dumps(
            {"10_acl": {"n_repeats": 10, "img_count": 20}, "2_extra": {"n_repeats": 2}}
        ),
    }


def make_lora(
    folder: Path,
    name: str = "acl-lora.safetensors",
    *,
    text_encoder: bool = False,
    metadata: Mapping[str, str] | None = None,
    blocks: int = 28,
    values: str = "random",
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    return write_lora(
        folder / name,
        blocks=blocks,
        modules="with_adaln",
        text_encoder=text_encoder,
        values=values,  # type: ignore[arg-type]
        rank=RANK,
        metadata=metadata,
    )


def make_loha(folder: Path, name: str = "loha.safetensors") -> Path:
    stem = "lora_unet_blocks_0_self_attn_q_proj"
    tensors = {
        f"{stem}.hada_w1_a": ("F32", (2, 8)),
        f"{stem}.hada_w1_b": ("F32", (8, 2)),
        f"{stem}.hada_w2_a": ("F32", (2, 8)),
        f"{stem}.hada_w2_b": ("F32", (8, 2)),
        f"{stem}.alpha": ("F32", ()),
    }
    folder.mkdir(parents=True, exist_ok=True)
    return write_safetensors(folder / name, tensors, {"ss_optimizer": "Lion"})
