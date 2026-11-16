"""The cells of `blocks`: the reference, one cell for each group of blocks, and the LoRA off."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from anima_merger.preview.block_ranges import BlockListError, parse_block_list
from anima_merger.preview.blocks_cells import (
    AXIS_NAME,
    OFF_LABEL,
    REFERENCE_LABEL,
    BlockSelection,
    block_cells,
    blocks_spec,
    group_selections,
    item_selections,
)
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.preview.grid_cells import group_cells
from anima_merger.preview.request import LoraUse, generation_request

CHECKPOINT = Path("/m/anima.safetensors")
LORA = Path("/l/style.safetensors")
FIXED = Path("/l/fixed.safetensors")


def base(*loras: LoraUse):  # type: ignore[no-untyped-def]
    return generation_request(
        {"checkpoint": CHECKPOINT, "blocks": 28, "prompt": "a cat", "seed": 7, "loras": loras}
    )


ALL = tuple(range(28))


def test_groups_are_labelled_with_their_blocks() -> None:
    made = group_selections(ALL, 4)

    assert [s.text for s in made] == ["0-6", "7-13", "14-20", "21-27"]
    assert made[0].blocks == tuple(range(7))
    assert group_selections((5, 6), 2) == (BlockSelection((5,)), BlockSelection((6,)))
    assert group_selections((0, 1, 2, 3, 5, 6), 1)[0].text == "0-3,5-6"


def test_the_cells_are_the_reference_each_group_and_the_lora_off() -> None:
    request = base(LoraUse(path=LORA, strength=0.8))

    axis, cells = block_cells(request, 0, group_selections(ALL, 2), 0.0)

    assert axis.name == AXIS_NAME and axis.flag == "x"
    assert axis.values == (REFERENCE_LABEL, "blocks 0-13 @0", "blocks 14-27 @0", OFF_LABEL)
    assert [c.file_name for c in cells] == [f"cell_0{n}.png" for n in (1, 2, 3, 4)]
    assert [c.number for c in cells] == [1, 2, 3, 4]
    assert [dict(c.values) for c in cells] == [{AXIS_NAME: label} for label in axis.values]
    reference, first, second, off = (c.request for c in cells)
    assert reference == request
    assert first.loras[0].strength == 0.8 and first.loras[0].block_scale.blocks == tuple(range(14))  # type: ignore[union-attr]
    assert second.loras[0].block_scale.blocks == tuple(range(14, 28))  # type: ignore[union-attr]
    assert off.loras == ()


def test_every_cell_has_the_same_prompt_seed_and_settings() -> None:
    request = base(LoraUse(path=LORA, strength=0.8))

    _, cells = block_cells(request, 0, group_selections(ALL, 3), 0.5)

    for cell in cells:
        assert (cell.request.prompt, cell.request.seed, cell.request.steps) == ("a cat", 7, 30)
    assert cells[1].request.loras[0].block_scale.value == 0.5  # type: ignore[union-attr]


def test_a_single_block_a_value_with_decimals_and_a_negative_value_read_clearly() -> None:
    request = base(LoraUse(path=LORA))

    axis, _ = block_cells(request, 0, (BlockSelection((5,)),), -0.5)
    assert axis.values[1] == "block 5 @-0.5"
    axis, _ = block_cells(request, 0, (BlockSelection((5, 6)),), -0.0)
    assert axis.values[1] == "blocks 5-6 @0"


def test_other_loras_stay_in_every_cell_and_only_the_analysed_one_goes_off() -> None:
    request = base(LoraUse(path=FIXED, strength=0.4), LoraUse(path=LORA, strength=0.8))

    _, cells = block_cells(request, 1, group_selections(ALL, 2), 0.0)

    assert [[lora.path for lora in c.request.loras] for c in cells] == [
        [FIXED, LORA], [FIXED, LORA], [FIXED, LORA], [FIXED],
    ]  # fmt: skip
    assert cells[1].request.loras[0].block_scale is None
    assert cells[1].request.loras[1].block_scale is not None


def test_each_cell_loads_the_model_on_its_own() -> None:
    request = base(LoraUse(path=LORA, strength=0.8))

    _, cells = block_cells(request, 0, group_selections(ALL, 4), 0.0)

    assert len(group_cells(cells, lambda cell: cell.request)) == 6


def test_the_names_are_padded_like_the_cells_of_a_grid() -> None:
    items = parse_block_list(",".join(str(n) for n in range(28)))
    selections, problems = item_selections(items, ALL, 28)

    axis, cells = block_cells(base(LoraUse(path=LORA)), 0, selections, 0.0)

    assert problems == [] and len(cells) == 30
    assert cells[0].file_name == "cell_01.png" and cells[-1].file_name == "cell_30.png"


def test_more_cells_than_a_grid_can_make_are_refused_before_any_is_made() -> None:
    selections = tuple(BlockSelection((n % 28,)) for n in range(MAX_CELLS - 1))

    with pytest.raises(BlockListError, match=rf"{MAX_CELLS + 1} cells.*{MAX_CELLS}"):
        block_cells(base(LoraUse(path=LORA)), 0, selections, 0.0)
    block_cells(base(LoraUse(path=LORA)), 0, selections[:-1], 0.0)


def test_items_keep_what_the_lora_touches_and_say_what_it_does_not() -> None:
    touched = (2, 3, 4, 9, 10)
    items = parse_block_list("0-3,9,5-6,30")

    selections, problems = item_selections(items, touched, 28)

    assert selections == (BlockSelection((2, 3)), BlockSelection((9,)))
    assert len(problems) == 2
    assert "5-6" in problems[0] and "no weights" in problems[0]
    assert "30" in problems[1] and "28 blocks" in problems[1] and "0 to 27" in problems[1]


def test_an_item_label_names_the_blocks_really_scaled_as_the_metadata_does() -> None:
    selections, _ = item_selections(parse_block_list("0-3,9"), (2, 3, 9), 28)

    axis, cells = block_cells(base(LoraUse(path=LORA)), 0, selections, 0.0)

    assert axis.values == ("ref", "blocks 2-3 @0", "block 9 @0", "off")
    assert cells[1].request.loras[0].block_scale.blocks == (2, 3)  # type: ignore[union-attr]


def test_two_items_that_scale_the_same_blocks_are_a_problem_not_two_equal_cells() -> None:
    selections, problems = item_selections(parse_block_list("0-3,1-3,2"), (2, 3), 28)

    assert selections == (BlockSelection((2, 3)), BlockSelection((2,)))
    assert len(problems) == 1 and "1-3" in problems[0] and "same blocks" in problems[0]
    assert "0-3" in problems[0] and "2-3" in problems[0]


def test_the_value_of_a_label_is_exact_so_two_values_are_two_runs() -> None:
    request = base(LoraUse(path=LORA))

    first, _ = block_cells(request, 0, (BlockSelection((5,)),), 0.1234567)
    second, _ = block_cells(request, 0, (BlockSelection((5,)),), 0.1234568)

    assert first.values[1] == "block 5 @0.1234567" and first.values != second.values


def test_too_many_groups_are_refused_with_the_most_that_can_be_made() -> None:
    with pytest.raises(BlockListError, match=rf"--groups.*limit is {MAX_CELLS}.*at most 98"):
        group_selections(ALL, 99)


def test_the_cells_become_the_spec_the_scores_are_made_from() -> None:
    request = base(LoraUse(path=LORA, strength=0.8))
    _axis, cells = block_cells(request, 0, group_selections((0, 1, 2, 3, 5, 6), 2), -0.5)

    spec = blocks_spec(cells, 0)

    assert [c.role for c in spec.cells] == ["ref", "group", "group", "off"]
    assert [c.file for c in spec.cells] == [c.file_name for c in cells]
    assert [(c.label, c.blocks, c.value) for c in spec.cells] == [
        ("ref", "", ""),
        ("blocks 0-2 @-0.5", "0-2", "-0.5"),
        ("blocks 3,5-6 @-0.5", "3,5-6", "-0.5"),
        ("off", "", ""),
    ]


def test_a_run_with_no_group_has_no_spec_to_score() -> None:
    _axis, cells = block_cells(base(LoraUse(path=LORA, strength=1.0)), 0, (), 0.0)

    with pytest.raises(ValidationError, match="at least 3"):
        blocks_spec(cells, 0)


def test_the_longest_list_of_blocks_a_model_has_fits_in_the_spec() -> None:
    request = generation_request(
        {
            "checkpoint": CHECKPOINT,
            "blocks": 52,
            "prompt": "a cat",
            "loras": (LoraUse(path=LORA, strength=1.0),),
        }
    )
    _axis, cells = block_cells(request, 0, (BlockSelection(tuple(range(0, 52, 2))),), 0.0)

    spec = blocks_spec(cells, 0)

    assert spec.cells[1].blocks == ",".join(str(n) for n in range(0, 52, 2))
