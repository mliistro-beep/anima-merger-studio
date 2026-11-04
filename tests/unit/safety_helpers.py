"""Helpers of the safety tests: checkpoints and LoRAs written with the real layout, tiny sizes."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.safety import Finding, LoadedCheckpoint
from tests.st_files import write_safetensors
from tests.synthetic import TINY_DIMS, SyntheticDims, checkpoint_layout
from tests.unit.arch_helpers import CONNECTOR_KEYS
from tests.unit.lora_helpers import header_from, lora_shapes

WIDER = replace(TINY_DIMS, hidden=16)


def checkpoint(
    tmp_path: Path,
    blocks: int = 28,
    *,
    name: str = "model.safetensors",
    dims: SyntheticDims = TINY_DIMS,
    metadata: Mapping[str, str] | None = None,
    connector: bool = False,
    alter: Callable[[dict[str, tuple[int, ...]]], None] | None = None,
) -> LoadedCheckpoint:
    shapes = dict(checkpoint_layout(blocks, dims=dims))
    if connector:
        shapes.update({f"net.{key}": shape for key, shape in CONNECTOR_KEYS.items()})
    if alter is not None:
        alter(shapes)
    path = tmp_path / name
    write_safetensors(path, {key: ("BF16", shape) for key, shape in shapes.items()}, metadata)
    header = read_header(path)
    return LoadedCheckpoint(detect_anima(header), header)


def lora(
    tmp_path: Path,
    blocks: int = 28,
    *,
    name: str = "lora.safetensors",
    metadata: Mapping[str, str] | None = None,
    **kwargs: object,
) -> IdentifiedLora:
    header = header_from(tmp_path / name, lora_shapes(blocks, **kwargs), metadata)
    identity = identify_lora(header)
    assert isinstance(identity, IdentifiedLora)
    return identity


def codes(findings: tuple[Finding, ...]) -> set[str]:
    return {str(finding.code) for finding in findings}
