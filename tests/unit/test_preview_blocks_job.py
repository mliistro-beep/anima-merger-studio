"""The cells of `blocks` as the sheet script reads them (untrusted data)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from anima_merger.preview.grid_sheet_job import (
    BlocksCell,
    BlocksSpec,
    SheetJob,
    SheetSpec,
    SheetTile,
    parse_job,
)


def cell(number: int, role: str, label: str = "x", blocks: str = "", value: str = "") -> BlocksCell:
    return BlocksCell.model_validate(
        {
            "file": f"cell_{number:02d}.png",
            "role": role,
            "label": label,
            "blocks": blocks,
            "value": value,
        }
    )


def test_a_run_is_the_reference_the_groups_and_the_lora_off() -> None:
    spec = BlocksSpec(
        cells=(cell(1, "ref"), cell(2, "group", blocks="0-3", value="0"), cell(3, "off"))
    )

    assert [c.role for c in spec.cells] == ["ref", "group", "off"]


def test_a_run_needs_at_least_one_group_between_the_reference_and_the_lora_off() -> None:
    with pytest.raises(ValidationError, match="at least 3"):
        BlocksSpec(cells=(cell(1, "ref"), cell(2, "off")))
    assert len(BlocksSpec(cells=(cell(1, "ref"), cell(2, "group"), cell(3, "off"))).cells) == 3


@pytest.mark.parametrize(
    "roles",
    [
        ("group", "group", "off"),
        ("ref", "group", "group"),
        ("ref", "off", "off"),
        ("ref", "ref", "off"),
    ],
)
def test_cells_in_another_order_are_refused(roles: tuple[str, ...]) -> None:
    cells = tuple(cell(n, role) for n, role in enumerate(roles, 1))

    with pytest.raises(ValidationError, match="reference, the groups and the LoRA off"):
        BlocksSpec(cells=cells)


def test_a_cell_named_twice_is_refused() -> None:
    with pytest.raises(ValidationError, match="named twice"):
        BlocksSpec(cells=(cell(1, "ref"), cell(1, "group"), cell(2, "off")))


@pytest.mark.parametrize("name", ["../cell_01.png", "cell_1.png", "cell_01-02.png", "x.png"])
def test_a_cell_that_is_not_a_cell_file_is_refused(name: str) -> None:
    with pytest.raises(ValidationError, match="cell_NN.png"):
        BlocksCell(file=name, role="ref", label="ref", blocks="", value="")


def test_a_text_with_a_control_character_or_too_long_is_refused() -> None:
    with pytest.raises(ValidationError, match="control character"):
        cell(1, "ref", label="a\nb")
    with pytest.raises(ValidationError, match="too long"):
        cell(1, "ref", blocks="9" * 301)


def test_a_sheet_job_carries_the_cells_to_score_or_none(tmp_path: Path) -> None:
    sheet = SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=("a", "b"),
        rows=("",),
        tiles=(SheetTile(file="cell_01.png", column=0, row=0),),
    )
    plain = SheetJob(folder=tmp_path, tile_width=8, tile_height=8, sheets=(sheet,))
    scored = plain.model_copy(
        update={"blocks": BlocksSpec(cells=(cell(1, "ref"), cell(2, "group"), cell(3, "off")))}
    )

    assert plain.blocks is None
    again = parse_job(SheetJob, scored.model_dump_json().encode(), tmp_path, "sheet request")
    assert again == scored
