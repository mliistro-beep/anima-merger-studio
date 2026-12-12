"""The trigger words the Preview page proposes for a LoRA, from its training metadata."""

import json
from pathlib import Path

from anima_merger.viewmodel.preview_triggers import suggested_triggers, triggers_text
from tests.st_files import write_safetensors

TENSORS = {"lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight": ("F32", (4, 8))}


def lora(tmp_path: Path, metadata: dict[str, str], name: str = "acl.safetensors") -> str:
    return str(write_safetensors(tmp_path / name, TENSORS, metadata))


def test_the_likely_trigger_of_the_metadata_is_proposed(tmp_path: Path) -> None:
    tags = {"10_acl": {"acl": 10, "solo": 10, "smile": 3}}
    path = lora(tmp_path, {"ss_tag_frequency": json.dumps(tags)})

    assert suggested_triggers(path) == ("acl",)
    assert triggers_text(("acl", "red hair")) == "acl, red hair"


def test_a_file_without_tags_or_unreadable_proposes_nothing(tmp_path: Path) -> None:
    assert suggested_triggers(lora(tmp_path, {}, "plain.safetensors")) == ()
    broken = tmp_path / "broken.safetensors"
    broken.write_bytes(b"not a model")
    assert suggested_triggers(str(broken)) == ()
    assert suggested_triggers(str(tmp_path / "missing.safetensors")) == ()
    assert suggested_triggers("  ") == ()
