"""The scale axis of `grid` as pure data: the blocks of the selection, the cells and their
labels."""

from pathlib import Path

import pytest

from anima_merger.preview.block_ranges import BlockListError, parse_block_selection
from anima_merger.preview.grid_axes import Axis, AxisError, AxisFacts, check_axes
from anima_merger.preview.grid_cells import ScaleTarget, expand_cells
from anima_merger.preview.grid_sheet import axis_label
from anima_merger.preview.request import BlockScale, GenerationRequest, LoraUse
from anima_merger.preview.scale_axis import relabel_scale, scale_blocks_of

FACTS = AxisFacts("a cat", 1, False, (), scale_blocks=True)


def request(*, blocks: int = 28) -> GenerationRequest:
    return GenerationRequest(
        checkpoint=Path("/m/a.safetensors"),
        blocks=blocks,
        prompt="a cat",
        loras=(LoraUse(path=Path("/l/a.safetensors"), strength=0.8),),
    )


def selection(text: str) -> tuple[tuple[int, int], ...]:
    return tuple((item.first, item.last) for item in parse_block_selection(text))


def test_a_selection_is_a_list_of_items_that_may_overlap() -> None:
    assert selection("8-11,10-12,3") == ((8, 11), (10, 12), (3, 3))


def test_a_selection_may_have_many_items() -> None:
    text = ",".join(str(n) for n in range(0, 200, 2))

    assert len(selection(text)) == 100


def test_a_selection_names_the_option_in_its_errors() -> None:
    with pytest.raises(BlockListError, match="--scale-blocks"):
        parse_block_selection("x", option="--scale-blocks")


def test_the_scale_axis_needs_the_blocks() -> None:
    axis = Axis("x", "scale", ("0.5",))

    with pytest.raises(AxisError, match="--scale-blocks"):
        check_axes([axis], AxisFacts("a cat", 1, False, ()))
    check_axes([axis], FACTS)


def test_the_scale_axis_refuses_a_model_axis() -> None:
    axes = [Axis("x", "scale", ("0.5",)), Axis("y", "model", ("a.safetensors",))]

    with pytest.raises(AxisError, match="model"):
        check_axes(axes, FACTS)


def touched(blocks: tuple[int, ...]) -> tuple[tuple[int, ...] | None, list[str]]:
    return scale_blocks_of(parse_block_selection("8-11,16-19"), blocks, 28, 1)


def test_the_blocks_really_scaled_are_those_the_lora_has_weights_in() -> None:
    blocks, problems = touched((9, 10, 17, 25))

    assert (blocks, problems) == ((9, 10, 17), [])


def test_blocks_the_lora_has_no_weights_in_are_a_problem() -> None:
    blocks, problems = touched((0, 1))

    assert blocks is None and "no weights" in problems[0] and "0-1" in problems[0]
    assert "--scale-blocks" in problems[0] and "LoRA 1" in problems[0]


def test_blocks_past_the_end_of_the_model_are_a_problem() -> None:
    blocks, problems = scale_blocks_of(parse_block_selection("20-30"), (21,), 28, 2)

    assert blocks is None and "28 blocks" in problems[0] and "28-30" in problems[0]


def test_the_cells_carry_the_scale_and_the_value_one_is_the_lora_unscaled() -> None:
    axes = [Axis("x", "scale", ("0", "0.5", "1"))]

    cells = expand_cells(request(), axes, {}, ScaleTarget(0, (12, 13, 14, 15)))

    scales = [cell.request.loras[0].block_scale for cell in cells]
    assert scales == [
        BlockScale(blocks=(12, 13, 14, 15), value=0.0),
        BlockScale(blocks=(12, 13, 14, 15), value=0.5),
        None,
    ]


def test_the_scale_goes_to_the_chosen_lora_only() -> None:
    base = request()
    two = base.model_copy(update={"loras": (*base.loras, LoraUse(path=Path("/l/b.safetensors")))})
    cells = expand_cells(two, [Axis("x", "scale", ("0.5",))], {}, ScaleTarget(1, (3,)))

    assert [lora.block_scale for lora in cells[0].request.loras] == [
        None, BlockScale(blocks=(3,), value=0.5),
    ]  # fmt: skip


def test_without_a_target_the_values_change_nothing() -> None:
    cells = expand_cells(request(), [Axis("x", "scale", ("0.5",))], {}, None)

    assert cells[0].request.loras[0].block_scale is None


def test_each_scale_is_its_own_load_and_a_one_shares_the_unscaled_load() -> None:
    from anima_merger.preview.grid_cells import group_cells

    axes = [Axis("x", "scale", ("0", "1")), Axis("y", "seed", ("1", "2"))]
    cells = expand_cells(request(), axes, {}, ScaleTarget(0, (3,)))

    groups = group_cells(cells, lambda cell: cell.request)
    assert [len(g) for g in groups] == [2, 2]


def test_the_labels_say_the_blocks_really_scaled_and_the_value() -> None:
    axes = [Axis("x", "scale", ("0", "0.50", "1")), Axis("y", "seed", ("1", "2"))]
    cells = expand_cells(request(), axes, {}, ScaleTarget(0, (12, 13, 14, 15)))

    new_axes, new_cells = relabel_scale(axes, cells, (12, 13, 14, 15))

    assert new_axes[0].name == "scale"
    assert new_axes[0].values == ("blocks 12-15 x0", "blocks 12-15 x0.5", "blocks 12-15 x1")
    assert new_axes[1] == axes[1]
    assert [dict(c.values)["scale"] for c in new_cells[:3]] == list(new_axes[0].values)
    assert [dict(c.values)["seed"] for c in new_cells[:4]] == ["1", "1", "1", "2"]
    assert [c.file_name for c in new_cells] == [c.file_name for c in cells]
    assert [c.request for c in new_cells] == [c.request for c in cells]


def test_a_single_block_and_several_runs_are_written_as_the_metadata_writes_them() -> None:
    axes = [Axis("x", "scale", ("-0.5",))]
    one = relabel_scale(axes, expand_cells(request(), axes, {}, ScaleTarget(0, (5,))), (5,))
    runs = relabel_scale(
        axes, expand_cells(request(), axes, {}, ScaleTarget(0, (1, 2, 5))), (1, 2, 5)
    )

    assert one[0][0].values == ("block 5 x-0.5",)
    assert runs[0][0].values == ("blocks 1-2,5 x-0.5",)


def test_the_sheet_shows_the_label_as_it_is() -> None:
    axis = Axis("x", "scale", ("blocks 12-15 x0.5",))

    assert axis_label(axis, "blocks 12-15 x0.5") == "blocks 12-15 x0.5"


def test_a_lora_number_goes_before_the_label() -> None:
    axes = [Axis("x", "scale", ("0.5",))]
    cells = expand_cells(request(), axes, {}, ScaleTarget(0, (5,)))

    new_axes, new_cells = relabel_scale(axes, cells, (5,), 2)

    assert new_axes[0].values == ("LoRA 2 block 5 x0.5",)
    assert dict(new_cells[0].values)["scale"] == "LoRA 2 block 5 x0.5"


@pytest.mark.parametrize("values", [("1", "1.0"), ("0", "-0")])
def test_values_that_are_the_same_number_are_refused_before_labels_are_made(
    values: tuple[str, ...],
) -> None:
    facts = AxisFacts("p", 1, False, (), scale_blocks=True)

    with pytest.raises(AxisError, match="same number"):
        check_axes([Axis("x", "scale", values)], facts)


def test_without_a_target_the_text_of_the_value_is_not_read() -> None:
    cells = expand_cells(request(), [Axis("x", "scale", ("not a number",))], {}, None)

    assert cells[0].request.loras[0].block_scale is None
