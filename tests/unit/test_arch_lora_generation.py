"""Which generation LoRAs are read against, and which generation a block index belongs to."""

import pytest

from anima_merger.core.arch import (
    GENERATIONS,
    generation_containing_block,
    lora_generation,
)


def test_loras_are_read_against_the_supported_generation() -> None:
    generation = lora_generation()
    assert generation.supported
    assert generation is GENERATIONS[28]


@pytest.mark.parametrize(
    ("index", "blocks"),
    [(0, 28), (27, 28), (28, 40), (39, 40), (40, 52), (51, 52)],
)
def test_the_smallest_generation_that_contains_a_block(index: int, blocks: int) -> None:
    found = generation_containing_block(index)
    assert found is not None and found.blocks == blocks


@pytest.mark.parametrize("index", [52, 1000])
def test_a_block_beyond_every_known_generation_has_none(index: int) -> None:
    assert generation_containing_block(index) is None
