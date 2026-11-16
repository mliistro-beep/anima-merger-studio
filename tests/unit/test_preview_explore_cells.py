"""The seeds and the cells of `explore`: one merge with random weights from its own seed."""

import inspect
import random
from pathlib import Path

import pytest

from anima_merger.core.weights_presets import random_weights
from anima_merger.preview.explore_cells import explore_cells
from anima_merger.preview.explore_seeds import (
    DEFAULT_HIGH,
    DEFAULT_LOW,
    EXPLORE_SEED_LIMIT,
    SEED_LIMIT,
    fresh_explore_seed,
    seed_label,
    weight_seeds,
)
from anima_merger.preview.grid_axes import LABEL_AXIS, MAX_CELLS
from anima_merger.preview.grid_cells import group_cells
from anima_merger.preview.request import generation_request

A = Path("/m/a.safetensors")
B = Path("/m/b.safetensors")


def base(**merge: object):  # type: ignore[no-untyped-def]
    values = {
        "sources": (A, B),
        "method": "weighted_sum",
        "low": 0.2,
        "high": 0.9,
        **merge,
    }
    return generation_request(
        {"checkpoint": A, "blocks": 28, "prompt": "a cat", "seed": 7, "merge": values}
    )


def test_the_seeds_are_the_same_for_the_same_explore_seed() -> None:
    assert weight_seeds(123, 8) == weight_seeds(123, 8)
    assert weight_seeds(123, 8) != weight_seeds(124, 8)


def test_the_seeds_are_distinct_and_inside_the_limit() -> None:
    seeds = weight_seeds(5, MAX_CELLS)

    assert len(seeds) == len(set(seeds)) == MAX_CELLS
    assert all(0 <= seed < SEED_LIMIT for seed in seeds)


def test_a_longer_run_starts_with_the_seeds_of_a_shorter_one() -> None:
    assert weight_seeds(9, 12)[:8] == weight_seeds(9, 8)


def test_the_seeds_come_from_a_generator_of_their_own_and_skip_repeats() -> None:
    random.seed(1)
    before = random.getstate()

    weight_seeds(42, 10)

    assert random.getstate() == before  # the global generator is never used
    # the derivation as the help writes it: randrange(SEED_LIMIT) from random.Random(explore_seed),
    # a repeated value skipped
    rng = random.Random(42)
    wanted: list[int] = []
    while len(wanted) < 10:
        value = rng.randrange(SEED_LIMIT)
        if value not in wanted:
            wanted.append(value)
    assert weight_seeds(42, 10) == tuple(wanted)


def test_a_repeated_draw_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    draws = iter([5, 5, 7, 5, 9])

    class Rigged(random.Random):
        def randrange(self, *args: object, **kwargs: object) -> int:
            return next(draws)

    monkeypatch.setattr("anima_merger.preview.explore_seeds.random.Random", lambda seed: Rigged())

    assert weight_seeds(1, 3) == (5, 7, 9)


def test_the_label_names_the_weight_seed() -> None:
    assert seed_label(12345) == "wseed 12345"


def test_a_fresh_explore_seed_is_a_whole_number_inside_its_limit() -> None:
    seeds = {fresh_explore_seed() for _ in range(20)}

    assert all(0 <= seed < EXPLORE_SEED_LIMIT for seed in seeds)
    assert len(seeds) > 1


def test_the_cells_are_the_base_merge_with_each_weight_seed() -> None:
    request = base()

    axis, cells = explore_cells(request, (11, 22, 33))

    assert axis.name == LABEL_AXIS and axis.flag == "x"
    assert axis.values == ("wseed 11", "wseed 22", "wseed 33")
    assert [c.file_name for c in cells] == ["cell_01.png", "cell_02.png", "cell_03.png"]
    assert [c.number for c in cells] == [1, 2, 3]
    assert [dict(c.values) for c in cells] == [{LABEL_AXIS: label} for label in axis.values]
    for cell, seed in zip(cells, (11, 22, 33), strict=True):
        merge = cell.request.merge
        assert merge is not None and merge.random_seed == seed
        assert (merge.low, merge.high, merge.method) == (0.2, 0.9, "weighted_sum")
        assert (merge.weights, merge.preset) == (None, None)
        assert cell.request.model_copy(update={"merge": None}) == request.model_copy(
            update={"merge": None}
        )  # the seed, prompt, size and steps are the same in every cell


def test_each_cell_loads_its_own_model() -> None:
    _, cells = explore_cells(base(), (1, 2, 3))

    assert len(group_cells(cells, lambda cell: cell.request)) == 3


def test_a_request_without_a_merge_is_refused() -> None:
    plain = generation_request({"checkpoint": A, "blocks": 28, "prompt": "p"})

    with pytest.raises(AssertionError):
        explore_cells(plain, (1,))


def test_the_default_bounds_are_those_of_the_random_weights_of_the_core() -> None:
    parameters = inspect.signature(random_weights).parameters

    assert (parameters["low"].default, parameters["high"].default) == (DEFAULT_LOW, DEFAULT_HIGH)
