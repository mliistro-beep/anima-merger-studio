"""Helpers of the remap tests: remap a file next to its source, and an independent oracle."""

import math
import random
import re
from pathlib import Path

from anima_merger.core.arch import manifest_between
from anima_merger.core.io import read_header
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.remap_lora import LoraRemapResult, remap_lora

_BLOCK = re.compile(r"(?<=blocks[._])(\d+)(?=[._])")


def remap(source: Path, name: str, target: int, **options: object) -> tuple[LoraRemapResult, Path]:
    """Remap `source` to a new file `name` next to it; the source is protected."""
    dest = source.parent / name
    result = remap_lora(
        read_header(source),
        dest,
        target,
        protected=[source],
        **options,  # type: ignore[arg-type]
    )
    return result, dest


def expected_name(key: str, source_blocks: int, target_blocks: int) -> str:
    """The oracle: the block of a DiT key moved by the manifest (text encoder, adapter untouched).

    Written with a regex on purpose: the tests must not share code with the implementation.
    """
    if key.startswith("lora_te_") or "llm_adapter" in key:
        return key
    manifest = manifest_between(source_blocks, target_blocks)
    return _BLOCK.sub(lambda m: str(manifest.new_position(int(m.group(1)))), key, count=1)


def identified(path: Path) -> IdentifiedLora:
    verdict = identify_lora(read_header(path))
    assert isinstance(verdict, IdentifiedLora), verdict
    return verdict


def checkpoint_with_connector(
    path: Path, *, blocks: int = 52, prefix: str = "net.", metadata: dict[str, str] | None = None
) -> Path:
    """A tiny checkpoint with fake Semantic Connector keys and random bytes everywhere."""
    from tests.st_files import write_safetensors
    from tests.synthetic import checkpoint_layout, encode_values
    from tests.unit.arch_helpers import CONNECTOR_KEYS

    shapes = dict(checkpoint_layout(blocks, prefix=prefix))
    shapes.update({prefix + key: shape for key, shape in CONNECTOR_KEYS.items()})
    rng = random.Random(blocks)
    tensors = {key: ("BF16", shape) for key, shape in shapes.items()}
    data = {
        key: encode_values("BF16", math.prod(shape), "random", rng) for key, shape in shapes.items()
    }
    return write_safetensors(path, tensors, metadata, data=data)
