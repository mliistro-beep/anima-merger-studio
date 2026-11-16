"""The sheet of a grid as data: names, labels, the header, the shortening and what the script
is given (no Pillow)."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from anima_merger.preview.grid_axes import Axis, parse_axis
from anima_merger.preview.grid_cells import expand_cells
from anima_merger.preview.grid_sheet import (
    axis_label,
    fit_text,
    header_line,
    sheet_job_of,
    sheet_names,
    shorten,
    tile_size,
)
from anima_merger.preview.grid_sheet_job import SheetJob, SheetSpec, SheetTile
from anima_merger.preview.request import generation_request

A = Path("/m/a.safetensors")
B = Path("/m/b.safetensors")
FOLDER = Path("/g")


def request(**more: object):  # type: ignore[no-untyped-def]
    return generation_request(
        {"checkpoint": A, "blocks": 28, "prompt": "a red cat", "seed": 5, **more}
    )


def make(*specs: str, **more: object) -> SheetJob:
    base = request(**more)
    axes = tuple(parse_axis(flag, spec) for flag, spec in zip("xyz", specs, strict=False))
    return sheet_job_of(base, axes, expand_cells(base, axes, {}), FOLDER)


def test_shorten_keeps_a_short_text_and_ends_a_long_one_with_an_ellipsis() -> None:
    assert shorten("abc", 5) == "abc"
    assert shorten("abcdefghij", 6) == "abc..."
    assert shorten("abcdefghij", 2) == ".."
    assert shorten("abc", 0) == ""


def test_fit_text_keeps_the_longest_text_that_fits_the_width() -> None:
    measure = len

    assert fit_text("short", 10, measure) == "short"
    assert fit_text("a very long label", 10, measure) == "a very ..."
    assert fit_text("anything", 0, measure) == ""
    assert fit_text("", 5, measure) == ""


def test_the_label_of_a_value_is_name_equals_value_and_a_model_shows_its_file_name() -> None:
    assert axis_label(parse_axis("x", "seed=1,2"), "2") == "seed = 2"
    assert axis_label(parse_axis("x", "model=/m/a.safetensors"), "/m/a.safetensors") == (
        "model = a.safetensors"
    )
    assert axis_label(parse_axis("x", "prompt=a,b"), "a\x1b[2Jb") == "prompt = a?[2Jb"


def test_the_sheet_is_named_sheet_and_with_a_z_axis_one_sheet_per_value() -> None:
    one = (parse_axis("x", "seed=1,2"),)
    three = (*one, parse_axis("y", "steps=1,2"), parse_axis("z", "cfg=1,2,3"))
    many = (parse_axis("x", "seed=1,2"), parse_axis("y", "steps=1,2"))
    hundred = (*many, parse_axis("z", "seed=" + ",".join(map(str, range(100)))))

    assert sheet_names(one) == ("sheet.jpg",)
    assert sheet_names(many) == ("sheet.jpg",)
    assert sheet_names(three) == ("sheet_z01.jpg", "sheet_z02.jpg", "sheet_z03.jpg")
    assert sheet_names(hundred)[99] == "sheet_z100.jpg"


def test_the_header_holds_the_base_values_that_are_not_on_an_axis() -> None:
    assert header_line(request(), ()) == (
        "model: a.safetensors, seed 5, steps 30, cfg 6.5, sampler er_sde, 1024x1024"
    )
    on_axes = (parse_axis("x", "seed=1,2"), parse_axis("y", "model=/m/b.safetensors"))
    assert header_line(request(), on_axes) == "steps 30, cfg 6.5, sampler er_sde, 1024x1024"
    more = (parse_axis("x", "steps=5"), parse_axis("y", "cfg=1"), parse_axis("z", "sampler=euler"))
    assert header_line(request(), more) == "model: a.safetensors, seed 5, 1024x1024"


def test_the_header_of_a_merge_names_its_sources() -> None:
    merged = request(merge={"sources": (A, B), "method": "weighted_sum", "weights": "global=1"})

    assert header_line(merged, ()).startswith("merge: a.safetensors + b.safetensors, seed 5")


def test_the_tile_has_512_pixels_on_its_longer_side() -> None:
    assert tile_size(request()) == (512, 512)
    assert tile_size(request(width=1024, height=768)) == (512, 384)
    assert tile_size(request(width=512, height=1024)) == (256, 512)
    assert tile_size(request(width=256, height=4096)) == (32, 512)
    assert tile_size(request(width=256, height=256)) == (512, 512)


def test_one_axis_makes_one_row_with_the_labels_of_the_values_across() -> None:
    job = make("seed=1,2,3")

    (sheet,) = job.sheets
    assert sheet.file_name == "sheet.jpg"
    assert sheet.columns == ("seed = 1", "seed = 2", "seed = 3") and sheet.rows == ("",)
    assert [(t.file, t.column, t.row) for t in sheet.tiles] == [
        ("cell_01.png", 0, 0), ("cell_02.png", 1, 0), ("cell_03.png", 2, 0),
    ]  # fmt: skip
    assert sheet.header == (header_line(request(), (parse_axis("x", "seed=1"),)),)
    assert job.folder == FOLDER and (job.tile_width, job.tile_height) == (512, 512)


def test_two_axes_put_x_across_and_y_down() -> None:
    (sheet,) = make("seed=1,2", "steps=10,20,30").sheets

    assert sheet.columns == ("seed = 1", "seed = 2")
    assert sheet.rows == ("steps = 10", "steps = 20", "steps = 30")
    assert [(t.file, t.column, t.row) for t in sheet.tiles][:4] == [
        ("cell_01-01.png", 0, 0), ("cell_02-01.png", 1, 0),
        ("cell_01-02.png", 0, 1), ("cell_02-02.png", 1, 1),
    ]  # fmt: skip


def test_a_z_axis_makes_one_sheet_per_value_each_labelled_with_its_value() -> None:
    job = make("seed=1,2", "steps=10,20", "cfg=3,4")

    first, second = job.sheets
    assert (first.file_name, second.file_name) == ("sheet_z01.jpg", "sheet_z02.jpg")
    assert first.header[-1] == "cfg = 3" and second.header[-1] == "cfg = 4"
    assert [t.file for t in second.tiles] == [
        "cell_01-01-02.png", "cell_02-01-02.png", "cell_01-02-02.png", "cell_02-02-02.png",
    ]  # fmt: skip
    assert all(len(sheet.tiles) == 4 for sheet in job.sheets)


def spec(**more: object) -> SheetSpec:
    values = {
        "file_name": "sheet.jpg",
        "header": ("h",),
        "columns": ("a",),
        "rows": ("",),
        "tiles": (SheetTile(file="cell_01.png", column=0, row=0),),
        **more,
    }
    return SheetSpec(**values)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "change",
    [
        {"file_name": "../sheet.jpg"},
        {"file_name": "other.jpg"},
        {"file_name": "sheet.jpg\n"},
        {"header": ("a\x1bb",)},
        {"header": ("x" * 301,)},
        {"header": tuple("x" for _ in range(5))},
        {"columns": ("a‮b",)},
        {"columns": ()},
        {"rows": ()},
        {"tiles": ()},
        {"columns": ("a",) * 11, "rows": ("b",) * 10},
        {"tiles": (SheetTile(file="cell_01.png", column=1, row=0),)},
        {"tiles": (SheetTile(file="cell_01.png", column=0, row=1),)},
    ],
)
def test_the_script_refuses_a_sheet_that_is_not_one_the_app_makes(
    change: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        spec(**change)


@pytest.mark.parametrize(
    "name", ["../cell_01.png", "/etc/passwd", "cell_1.png", "cell_01.PNG", "x"]
)
def test_a_tile_names_a_cell_file_and_nothing_else(name: str) -> None:
    with pytest.raises(ValidationError):
        SheetTile(file=name, column=0, row=0)


def test_a_job_has_a_bounded_tile_and_a_folder_that_is_absolute() -> None:
    ok = {"folder": FOLDER, "tile_width": 512, "tile_height": 512, "sheets": (spec(),)}
    SheetJob(**ok)  # type: ignore[arg-type]
    for change in (
        {"folder": Path("rel")},
        {"tile_width": 0},
        {"tile_height": 513},
        {"sheets": ()},
    ):
        with pytest.raises(ValidationError):
            SheetJob(**{**ok, **change})  # type: ignore[arg-type]


def test_the_cells_of_blocks_are_labelled_by_their_own_text_and_are_one_row_of_a_sheet() -> None:
    from anima_merger.preview.blocks_cells import block_cells, group_selections
    from anima_merger.preview.request import LoraUse

    request = generation_request(
        {
            "checkpoint": Path("/m/a.safetensors"),
            "blocks": 28,
            "prompt": "p",
            "loras": (LoraUse(path=Path("/l/s.safetensors")),),
        }
    )
    axis, cells = block_cells(request, 0, group_selections(tuple(range(28)), 2), 0.0)

    job = sheet_job_of(request, (axis,), cells, Path("/g"))

    assert axis_label(axis, "blocks 0-13 @0") == "blocks 0-13 @0"
    assert job.sheets[0].columns == ("ref", "blocks 0-13 @0", "blocks 14-27 @0", "off")
    assert job.sheets[0].rows == ("",) and len(job.sheets[0].tiles) == 4
    assert "cell" not in header_line(request, (axis,))


def test_a_blocks_run_hands_its_spec_to_the_sheet_job() -> None:
    from anima_merger.preview.grid_sheet_job import BlocksCell, BlocksSpec

    spec = BlocksSpec(
        cells=(
            BlocksCell(file="cell_01.png", role="ref", label="ref", blocks="", value=""),
            BlocksCell(file="cell_02.png", role="group", label="g", blocks="0", value="0"),
            BlocksCell(file="cell_03.png", role="off", label="off", blocks="", value=""),
        )
    )
    request = generation_request(
        {"checkpoint": Path("/m/a.safetensors"), "blocks": 28, "prompt": "p"}
    )
    axis = Axis("x", "seed", ("1", "2"))
    cells = expand_cells(request, (axis,), {})

    assert sheet_job_of(request, (axis,), cells, Path("/g"), spec).blocks == spec
    assert sheet_job_of(request, (axis,), cells, Path("/g")).blocks is None
