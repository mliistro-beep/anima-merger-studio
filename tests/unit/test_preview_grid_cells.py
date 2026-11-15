"""The cells of a grid: one request each, in reading order, named by their position."""

from pathlib import Path

import pytest

from anima_merger.preview.grid_axes import parse_axis
from anima_merger.preview.grid_cells import Cell, expand_cells, group_cells
from anima_merger.preview.request import GenerationRequestError, generation_request

A = Path("/m/a.safetensors")
B = Path("/m/b.safetensors")
LORA = Path("/l/style.safetensors")
BASE_VALUES = {"checkpoint": A, "blocks": 28, "prompt": "a cat on a red sofa", "seed": 5}


def base(**more: object):  # type: ignore[no-untyped-def]
    return generation_request({**BASE_VALUES, **more})


def cells(request, *specs: str, blocks: dict[Path, int] | None = None) -> tuple[Cell, ...]:  # type: ignore[no-untyped-def]
    axes = tuple(parse_axis(flag, spec) for flag, spec in zip("xyz", specs, strict=False))
    return expand_cells(request, axes, blocks or {})


def test_one_axis_makes_one_cell_per_value_named_by_its_position() -> None:
    made = cells(base(), "seed=1,2,3")

    assert [cell.request.seed for cell in made] == [1, 2, 3]
    assert [cell.file_name for cell in made] == ["cell_01.png", "cell_02.png", "cell_03.png"]
    assert [cell.number for cell in made] == [1, 2, 3]


def test_two_axes_run_x_fastest_and_the_name_says_x_then_y() -> None:
    made = cells(base(), "seed=1,2", "steps=10,20,30")

    assert [(c.request.seed, c.request.steps) for c in made] == [
        (1, 10), (2, 10), (1, 20), (2, 20), (1, 30), (2, 30),
    ]  # fmt: skip
    assert [c.file_name for c in made][:4] == [
        "cell_01-01.png", "cell_02-01.png", "cell_01-02.png", "cell_02-02.png",
    ]  # fmt: skip


def test_three_axes_have_three_positions_and_z_changes_last() -> None:
    made = cells(base(), "seed=1,2", "steps=10,20", "cfg=3,4")

    assert made[0].file_name == "cell_01-01-01.png"
    assert made[-1].file_name == "cell_02-02-02.png"
    assert [c.request.cfg for c in made] == [3.0] * 4 + [4.0] * 4


def test_the_names_are_padded_for_the_longest_axis() -> None:
    values = ",".join(str(n) for n in range(100))

    made = cells(base(), f"seed={values}")

    assert made[0].file_name == "cell_001.png" and made[-1].file_name == "cell_100.png"


def test_a_cell_says_the_value_of_each_axis() -> None:
    made = cells(base(), "seed=1,2", "sampler=euler,er_sde")

    assert made[1].values == (("seed", "2"), ("sampler", "euler"))


def test_what_the_axes_do_not_change_stays_as_the_base_has_it() -> None:
    made = cells(base(negative_prompt="blurry", width=512), "steps=5")

    assert made[0].request.negative_prompt == "blurry" and made[0].request.width == 512


def test_a_value_outside_the_limits_of_the_request_is_refused_naming_it() -> None:
    with pytest.raises(GenerationRequestError, match="steps"):
        cells(base(), "steps=10,9999")


def test_prompt_search_and_replace_changes_every_occurrence_of_the_first_value() -> None:
    made = cells(base(prompt="red cat, red sofa"), "prompt=red,blue,green")

    assert [c.request.prompt for c in made] == [
        "red cat, red sofa", "blue cat, blue sofa", "green cat, green sofa",
    ]  # fmt: skip


def test_the_strength_axis_changes_only_that_lora() -> None:
    other = Path("/l/other.safetensors")
    request = base(loras=({"path": LORA, "strength": 0.5}, {"path": other, "strength": 0.7}))

    made = cells(request, "strength2=0.1,0.9")

    assert [[lora.strength for lora in c.request.loras] for c in made] == [[0.5, 0.1], [0.5, 0.9]]
    assert made[0].request.loras[1].path == other


MERGE = {
    "sources": (A, B),
    "method": "weighted_sum",
    "weights": "global=0.5",
}


def test_the_weight_axis_sets_the_global_weight_of_the_merge() -> None:
    request = base(merge=MERGE)
    request = generation_request({**BASE_VALUES, "merge": {**MERGE, "weights": None}})

    made = cells(request, "weight=0.2,0.8")

    assert [c.request.merge.weights for c in made] == ["global=0.2", "global=0.8"]  # type: ignore[union-attr]
    assert made[0].request.merge.sources == (A, B)  # type: ignore[union-attr]


def test_the_method_and_preset_axes_change_the_merge() -> None:
    by_method = cells(base(merge=MERGE), "method=weighted_sum,slerp")
    by_preset = cells(
        generation_request({**BASE_VALUES, "merge": {**MERGE, "weights": None}}),
        "preset=ramp_up,flat",
    )

    assert [c.request.merge.method for c in by_method] == ["weighted_sum", "slerp"]  # type: ignore[union-attr]
    assert [c.request.merge.preset for c in by_preset] == ["ramp_up", "flat"]  # type: ignore[union-attr]


def test_the_model_axis_changes_the_checkpoint_and_takes_its_block_count() -> None:
    made = cells(base(), "model=/m/a.safetensors,/m/b.safetensors", blocks={A: 28, B: 40})

    assert [(c.request.checkpoint, c.request.blocks) for c in made] == [(A, 28), (B, 40)]


def test_a_model_without_a_known_block_count_is_refused() -> None:
    with pytest.raises(GenerationRequestError, match="b.safetensors"):
        cells(base(), "model=/m/a.safetensors,/m/b.safetensors", blocks={A: 28})


def test_an_axis_of_the_merge_without_a_merge_is_refused() -> None:
    with pytest.raises(GenerationRequestError, match="--merge"):
        cells(base(), "method=weighted_sum,slerp")


def test_cells_that_change_only_the_sampling_share_one_load() -> None:
    made = cells(base(), "seed=1,2,3", "steps=10,20")

    groups = group_cells(made, lambda cell: cell.request)

    assert len(groups) == 1 and groups[0] == made


def test_a_strength_axis_makes_one_load_per_value_and_keeps_the_order_of_the_cells() -> None:
    request = base(loras=({"path": LORA, "strength": 0.5},))
    made = cells(request, "seed=1,2", "strength1=0.2,0.8")

    groups = group_cells(made, lambda cell: cell.request)

    assert [[c.number for c in group] for group in groups] == [[1, 2], [3, 4]]


def test_the_model_axis_groups_the_cells_by_checkpoint_in_the_order_of_first_use() -> None:
    made = cells(
        base(), "seed=1,2", "model=/m/a.safetensors,/m/b.safetensors", blocks={A: 28, B: 28}
    )

    groups = group_cells(made, lambda cell: cell.request)

    assert [[c.request.checkpoint.name for c in group] for group in groups] == [
        ["a.safetensors"] * 2,
        ["b.safetensors"] * 2,
    ]


def test_merges_with_other_weights_are_other_loads_and_equal_merges_are_one() -> None:
    request = generation_request({**BASE_VALUES, "merge": {**MERGE, "weights": None}})
    made = cells(request, "seed=1,2", "weight=0.2,0.8")

    groups = group_cells(made, lambda cell: cell.request)

    assert len(groups) == 2 and all(len(group) == 2 for group in groups)


@pytest.mark.parametrize("text", ["9" * 5000, "--5", "x"])
def test_a_value_that_cannot_be_converted_is_an_axis_error_not_a_traceback(text: str) -> None:
    from anima_merger.preview.grid_axes import AxisError
    from anima_merger.preview.grid_cells import request_values

    with pytest.raises(AxisError, match="whole number"):
        expand_cells(base(), (parse_axis("x", f"seed={text},1"),), {})
    if not text.startswith("9"):
        with pytest.raises(AxisError, match="not a number"):
            expand_cells(base(), (parse_axis("x", f"cfg={text},1"),), {})
    assert request_values(base())  # the helper stays usable
