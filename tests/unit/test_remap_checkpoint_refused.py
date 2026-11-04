"""M1.7 part E: a checkpoint alone is never remapped to more blocks; the refusal explains why."""

from pathlib import Path

import pytest

from anima_merger.core.arch import CannotRemapDown, LoraNotCheckpoint, UnknownBlockCount
from anima_merger.core.io import read_header
from anima_merger.core.remap_checkpoint import remap_checkpoint
from anima_merger.core.remap_errors import CheckpointRemapNotSupported, NothingToRemap
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.conversion_helpers import names_in_dir


def attempt(source: Path, target: int) -> None:
    remap_checkpoint(
        read_header(source), source.parent / "out.safetensors", target, protected=[source]
    )


@pytest.mark.parametrize(("blocks", "target"), [(28, 40), (28, 52), (40, 52)])
def test_going_up_is_refused_with_the_reasons_and_the_way_out(
    tmp_path: Path, blocks: int, target: int
) -> None:
    source = write_checkpoint(tmp_path / "a.safetensors", blocks=blocks)
    with pytest.raises(CheckpointRemapNotSupported) as caught:
        attempt(source, target)
    text = str(caught.value)
    assert str(source) in text
    assert f"{blocks} blocks" in text
    assert f"{target} blocks" in text
    assert "copies" in text  # the new blocks would be copies of old ones
    assert "merge" in text  # what to do instead
    assert "larger" in text
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_the_missing_pos_embedder_is_named_only_when_the_file_lacks_it(tmp_path: Path) -> None:
    small = write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    medium = write_checkpoint(tmp_path / "b.safetensors", blocks=40)
    with pytest.raises(CheckpointRemapNotSupported) as without:
        attempt(small, 40)
    with pytest.raises(CheckpointRemapNotSupported) as with_it:
        attempt(medium, 52)
    assert "also has pos_embedder" in str(without.value)
    assert "also has" not in str(with_it.value)
    assert ".." not in str(with_it.value)


def test_the_same_or_a_smaller_or_an_unknown_target_are_the_usual_errors(tmp_path: Path) -> None:
    source = write_checkpoint(tmp_path / "a.safetensors", blocks=40)
    with pytest.raises(NothingToRemap):
        attempt(source, 40)
    with pytest.raises(CannotRemapDown):
        attempt(source, 28)
    with pytest.raises(UnknownBlockCount):
        attempt(source, 41)
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_a_lora_is_told_it_is_not_a_checkpoint(tmp_path: Path) -> None:
    source = write_lora(tmp_path / "l.safetensors", blocks=28)
    with pytest.raises(LoraNotCheckpoint):
        attempt(source, 40)
