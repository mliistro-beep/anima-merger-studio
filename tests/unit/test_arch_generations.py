"""Synthetic 40 and 52 block checkpoints, plain and with the Semantic Connector, are usable."""

from pathlib import Path

import pytest

from anima_merger.core.arch import detect_anima
from anima_merger.core.inspect import FileKind, inspect_file
from tests.unit.arch_helpers import add_connector, tiny_shapes, write_shapes

CASES = [
    (40, False, "anima-2.9b", "checkpoint-40"),
    (52, False, "anima-3.8b", "checkpoint-52"),
    (52, True, "anima-3.8b", "checkpoint-52-semantic-connector"),
]


@pytest.mark.parametrize(("blocks", "connector", "generation", "group"), CASES)
def test_the_synthetic_checkpoint_is_detected_and_classified(
    tmp_path: Path, blocks: int, connector: bool, generation: str, group: str
) -> None:
    shapes = tiny_shapes(blocks)
    if connector:
        add_connector(shapes)
    path = tmp_path / "m.safetensors"
    header = write_shapes(path, shapes)
    model = detect_anima(header)
    assert (model.block_count, model.generation) == (blocks, generation)
    assert (model.variant is not None) is connector
    assert len(model.keys) == len(shapes)
    report = inspect_file(path)
    assert report.kind is FileKind.CHECKPOINT
    assert report.group == group
    assert report.checkpoint is not None and report.checkpoint.block_count == blocks
