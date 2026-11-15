"""The time a grid is expected to take: the loads and the steps, scaled by the pixels."""

from pathlib import Path

from anima_merger.preview.grid_estimate import (
    LOAD_SECONDS,
    MERGE_LOAD_SECONDS,
    STEP_SECONDS,
    estimate_seconds,
    format_duration,
)
from anima_merger.preview.request import GenerationRequest, generation_request


def request(**more: object) -> GenerationRequest:
    values = {"checkpoint": Path("/m/a.safetensors"), "blocks": 28, "prompt": "p"}
    return generation_request({**values, **more})


def test_one_cell_costs_one_load_and_its_steps_at_the_reference_size() -> None:
    assert estimate_seconds([request(steps=10)], loads=1) == LOAD_SECONDS + 10 * STEP_SECONDS


def test_the_steps_are_scaled_by_the_pixels() -> None:
    half = request(steps=10, width=512, height=1024)

    assert estimate_seconds([half], loads=0) == 10 * STEP_SECONDS / 2


def test_cells_add_up_and_each_load_costs_the_same() -> None:
    cells = [request(steps=10), request(steps=20)]

    assert estimate_seconds(cells, loads=2) == 2 * LOAD_SECONDS + 30 * STEP_SECONDS


def test_a_merge_adds_its_own_time_to_every_load() -> None:
    cells = [request(steps=10)]

    assert estimate_seconds(cells, loads=3, merging=True) == (
        3 * (LOAD_SECONDS + MERGE_LOAD_SECONDS) + 10 * STEP_SECONDS
    )


def test_the_load_and_merge_costs_are_those_measured_on_the_reference_card() -> None:
    # RTX 3060, 2026-11-15: a reload with LoRAs about 8 s, a merge of two 28-block models about 47 s
    assert (LOAD_SECONDS, MERGE_LOAD_SECONDS) == (10, 40)


def test_the_duration_is_said_in_the_largest_units_that_matter() -> None:
    assert format_duration(45) == "45 s"
    assert format_duration(200) == "3 min 20 s"
    assert format_duration(3900) == "1 h 05 min"
    assert format_duration(0.4) == "1 s"
