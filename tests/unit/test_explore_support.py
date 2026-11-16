"""The small additions that `explore` makes to the code it shares with `generate` and `grid`."""

from pathlib import Path

import pytest

from anima_merger.cli_generate_merge_text import SAVED_AS, ready_merge_command
from anima_merger.cli_grid_format import resume_text
from anima_merger.core.weights_errors import InvalidWeightValue
from anima_merger.core.weights_presets import ordered_bounds
from anima_merger.preview.explore_cells import explore_cells
from anima_merger.preview.explore_seeds import SEED_LIMIT, weight_seeds
from anima_merger.preview.grid_folder import grid_description
from anima_merger.preview.request import MergeUse, generation_request

A = Path("/m/a.safetensors")
B = Path("/m/b.safetensors")


def request(**merge: object):  # type: ignore[no-untyped-def]
    values = {"sources": (A, B), "method": "weighted_sum", **merge}
    return generation_request({"checkpoint": A, "blocks": 28, "prompt": "p", "merge": values})


def test_the_ready_merge_line_takes_the_name_of_the_output() -> None:
    use = request(random_seed=5, low=0.1, high=0.9).merge
    assert use is not None

    line = ready_merge_command(use, out="mine.safetensors")

    assert line is not None
    assert line.endswith("--random-seed 5 --low 0.1 --high 0.9 --out mine.safetensors")
    assert ready_merge_command(use) == line.replace("mine.safetensors", SAVED_AS)


def test_the_ready_merge_line_quotes_the_output_name() -> None:
    use = request(random_seed=5).merge
    assert use is not None

    line = ready_merge_command(use, out="my merge.safetensors")

    assert line is not None and line.endswith("--out 'my merge.safetensors'")


def test_bounds_are_checked_as_weights_and_must_be_in_order() -> None:
    assert ordered_bounds(0.1, 0.9) == (0.1, 0.9)
    with pytest.raises(InvalidWeightValue, match="above the upper bound"):
        ordered_bounds(0.9, 0.1)
    with pytest.raises(InvalidWeightValue, match="not a finite number"):
        ordered_bounds(0.0, 1e9)


def test_the_resume_text_of_a_grid_is_unchanged_and_explore_adds_its_seed() -> None:
    folder = Path("/o/run one")

    assert resume_text(folder, out_given=True) == "Run the same command again to resume the rest"
    assert resume_text(folder, out_given=False) == (
        "To resume the rest, run the same command with --out '/o/run one'"
    )
    assert resume_text(folder, out_given=True, explore_seed=77, explore_count=4) == (
        "To resume the rest, run the same command again with --explore-seed 77 and --count 4"
    )
    assert resume_text(folder, out_given=False, explore_seed=77, explore_count=4) == (
        "To resume the rest, run the same command with --out '/o/run one' and --explore-seed 77 "
        "and --count 4"
    )


def test_the_explore_seed_is_part_of_the_definition_of_the_grid_only_for_explore() -> None:
    base = request(low=0.0, high=1.0)
    axis, cells = explore_cells(base, (1, 2))

    plain = grid_description(base, (axis,), cells, "1.0")
    one = grid_description(base, (axis,), cells, "1.0", explore_seed=5)
    other = grid_description(base, (axis,), cells, "1.0", explore_seed=6)

    definition: dict[str, object] = plain["definition"]  # type: ignore[assignment]
    assert "explore" not in definition
    assert one["definition"] != plain["definition"] != other["definition"]
    assert one["definition"] != other["definition"]
    assert one["definition"]["explore"] == {"seed": 5}  # type: ignore[index]


def test_the_method_and_the_new_blocks_are_quoted_for_a_shell() -> None:
    use = MergeUse.model_construct(
        sources=(A, B), method="a b; x", new_blocks="c d",  # type: ignore[arg-type]
        random_seed=1, weights=None,
        preset=None, low=None, high=None,
    )  # fmt: skip

    line = ready_merge_command(use)

    assert line is not None
    assert "--method 'a b; x'" in line and "--new-blocks 'c d'" in line


@pytest.mark.parametrize("count", [0, -1, SEED_LIMIT + 1])
def test_a_count_that_cannot_be_drawn_is_refused(count: int) -> None:
    with pytest.raises(ValueError, match="count"):
        weight_seeds(1, count)


def test_all_the_seeds_can_be_drawn_when_the_count_is_the_limit_of_a_small_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("anima_merger.preview.explore_seeds.SEED_LIMIT", 5)

    assert sorted(weight_seeds(1, 5)) == [0, 1, 2, 3, 4]
