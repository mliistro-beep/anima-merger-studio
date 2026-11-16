"""Where everything goes on a sheet, with the width of a text given by a function (no Pillow)."""

from pathlib import Path

from anima_merger.preview.grid_axes import parse_axis
from anima_merger.preview.grid_cells import expand_cells
from anima_merger.preview.grid_sheet import sheet_job_of
from anima_merger.preview.grid_sheet_job import SheetSpec, SheetTile
from anima_merger.preview.grid_sheet_layout import (
    GAP,
    MARGIN,
    MIN_LABEL_CHARS,
    MIN_WIDTH,
    PAD,
    DiffCell,
    FrameOp,
    TextOp,
    TileOp,
    plan_sheet,
)
from anima_merger.preview.request import generation_request

LINE = 10


def measure(text: str) -> int:
    return 5 * len(text)


def sheet(columns: int, rows: int, *, labels: bool = True, header: tuple[str, ...] = ("h",)):  # type: ignore[no-untyped-def]
    return SheetSpec(
        file_name="sheet.jpg",
        header=header,
        columns=tuple(f"c{n}" for n in range(columns)),
        rows=tuple(f"r{n}" for n in range(rows)) if labels else ("",) * rows,
        tiles=tuple(
            SheetTile(file=f"cell_{c + 1:02d}-{r + 1:02d}.png", column=c, row=r)
            for r in range(rows)
            for c in range(columns)
        ),
    )


def texts(ops: tuple[object, ...]) -> list[TextOp]:
    return [op for op in ops if isinstance(op, TextOp)]


def tiles(ops: tuple[object, ...]) -> list[TileOp]:
    return [op for op in ops if isinstance(op, TileOp)]


def test_the_tiles_are_placed_in_rows_and_columns_below_the_header_and_labels() -> None:
    plan = plan_sheet(sheet(2, 2), (100, 80), measure, LINE)

    x0 = MARGIN + 5 * 2 + PAD  # the widest row label is two characters
    y0 = MARGIN + (LINE + 4) + LINE + PAD  # one header line, then the column labels
    assert [(t.x, t.y, t.width, t.height, t.file) for t in tiles(plan.ops)] == [
        (x0, y0, 100, 80, "cell_01-01.png"),
        (x0 + 100 + GAP, y0, 100, 80, "cell_02-01.png"),
        (x0, y0 + 80 + GAP, 100, 80, "cell_01-02.png"),
        (x0 + 100 + GAP, y0 + 80 + GAP, 100, 80, "cell_02-02.png"),
    ]
    assert plan.height == y0 + 2 * 80 + GAP + MARGIN
    assert plan.width == MIN_WIDTH


def test_a_wide_sheet_is_as_wide_as_its_columns() -> None:
    plan = plan_sheet(sheet(4, 1, labels=False), (512, 512), measure, LINE)

    assert plan.width == MARGIN + 4 * 512 + 3 * GAP + MARGIN
    assert tiles(plan.ops)[0].x == MARGIN  # no room is kept for labels that are not there


def test_the_labels_are_over_their_column_and_beside_their_row() -> None:
    plan = plan_sheet(sheet(2, 2), (100, 80), measure, LINE)

    placed = {op.text: (op.x, op.y) for op in texts(plan.ops)}
    x0 = MARGIN + 10 + PAD
    top = MARGIN + LINE + 4
    assert placed["c0"] == (x0, top) and placed["c1"] == (x0 + 100 + GAP, top)
    assert placed["r0"][0] == MARGIN and placed["r1"][0] == MARGIN
    assert placed["r1"][1] - placed["r0"][1] == 80 + GAP
    assert placed["h"] == (MARGIN, MARGIN)


def test_each_header_line_has_its_own_line() -> None:
    plan = plan_sheet(sheet(1, 1, header=("one", "two")), (100, 80), measure, LINE)

    placed = {op.text: op.y for op in texts(plan.ops)}
    assert placed["two"] - placed["one"] == LINE + 4


def test_a_label_wider_than_its_box_is_shortened_with_an_ellipsis() -> None:
    long = SheetSpec(
        file_name="sheet.jpg",
        header=("x" * 300,),
        columns=("a very long label of a column",),
        rows=("y" * 100,),
        tiles=(SheetTile(file="cell_01.png", column=0, row=0),),
    )

    plan = plan_sheet(long, (50, 50), measure, LINE)

    shown = {op.text for op in texts(plan.ops)}
    assert all(measure(text) <= plan.width for text in shown)
    assert any(text.endswith("...") for text in shown) and len(shown) == 3
    assert "a very long label of a column" not in shown


def test_a_place_without_a_cell_is_left_empty() -> None:
    partial = SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=("a", "b"),
        rows=("",),
        tiles=(SheetTile(file="cell_02.png", column=1, row=0),),
    )

    assert [t.file for t in tiles(plan_sheet(partial, (10, 10), measure, LINE).ops)] == [
        "cell_02.png"
    ]


def long_sheet() -> SheetSpec:
    return SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=("seed = 123456", "seed = 654321"),
        rows=("row one", "row two"),
        tiles=tuple(
            SheetTile(file=f"cell_{c + 1:02d}-{r + 1:02d}.png", column=c, row=r)
            for r in range(2)
            for c in range(2)
        ),
    )


def test_a_very_narrow_tile_still_gets_a_column_label_that_does_not_run_into_the_next() -> None:
    plan = plan_sheet(long_sheet(), (12, 400), measure, LINE)

    labels = [op for op in texts(plan.ops) if op.text.startswith("s")]
    assert len(labels) == 2 and all(len(op.text) >= MIN_LABEL_CHARS for op in labels)
    assert labels[0].x + measure(labels[0].text) <= labels[1].x
    placed = tiles(plan.ops)
    assert placed[1].x - placed[0].x - GAP >= measure(labels[0].text)  # room for the label


def test_a_very_flat_tile_keeps_its_row_label_inside_the_sheet() -> None:
    plan = plan_sheet(long_sheet(), (400, 4), measure, LINE)

    rows = [op for op in texts(plan.ops) if op.text.startswith("row")]
    first_tile = tiles(plan.ops)[0]
    assert rows and all(op.y >= first_tile.y for op in rows)
    assert rows[0].y == first_tile.y


def one_row(columns: int) -> SheetSpec:
    return SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=tuple(f"c{n}" for n in range(columns)),
        rows=("",),
        tiles=tuple(
            SheetTile(file=f"cell_{n + 1:02d}.png", column=n, row=0) for n in range(columns)
        ),
    )


def test_a_long_row_is_wrapped_at_four_columns_with_the_labels_over_each_part() -> None:
    plan = plan_sheet(one_row(9), (100, 80), measure, LINE)

    placed = tiles(plan.ops)
    top = MARGIN + LINE + 4
    band = LINE + PAD + 80
    columns = [(t.x - MARGIN) // (100 + GAP) for t in placed]
    bands = [(t.y - (top + LINE + PAD)) // (band + 2 * GAP) for t in placed]
    assert columns == [0, 1, 2, 3, 0, 1, 2, 3, 0]
    assert bands == [0, 0, 0, 0, 1, 1, 1, 1, 2]
    labels = {op.text: op.y for op in texts(plan.ops) if op.text.startswith("c")}
    assert labels["c0"] == top and labels["c4"] == top + band + 2 * GAP
    assert plan.width == MIN_WIDTH
    assert plan.height == top + 3 * band + 2 * (2 * GAP) + MARGIN


def test_a_row_of_four_columns_or_less_is_not_wrapped() -> None:
    plan = plan_sheet(one_row(4), (100, 80), measure, LINE)

    assert len({t.y for t in tiles(plan.ops)}) == 1
    assert plan.height == MARGIN + LINE + 4 + LINE + PAD + 80 + MARGIN


def test_a_sheet_with_row_labels_is_never_wrapped() -> None:
    wide = SheetSpec(
        file_name="sheet.jpg",
        header=("h",),
        columns=tuple(f"c{n}" for n in range(6)),
        rows=("only row",),
        tiles=tuple(SheetTile(file=f"cell_{n + 1:02d}-01.png", column=n, row=0) for n in range(6)),
    )

    assert len({t.y for t in tiles(plan_sheet(wide, (50, 40), measure, LINE).ops)}) == 1


def diff_cells(files: tuple[str, ...], *, lines: int = 2) -> tuple[DiffCell, ...]:
    return tuple(
        DiffCell(
            cell=name,
            file=None if n == 0 else name.replace("cell_", "diff_"),
            captions=("reference",) if n == 0 else tuple(f"line {k}" for k in range(lines)),
        )
        for n, name in enumerate(files)
    )


def test_the_difference_images_and_their_captions_go_under_each_cell() -> None:
    sheet = one_row(3)
    files = tuple(t.file for t in sheet.tiles)

    plan = plan_sheet(sheet, (100, 80), measure, LINE, diff_cells(files))

    placed = {t.file: t for t in tiles(plan.ops)}
    assert "diff_01.png" not in placed  # the reference has none
    assert placed["diff_02.png"].x == placed["cell_02.png"].x
    assert placed["diff_02.png"].y == placed["cell_02.png"].y + 80 + GAP
    captions = {op.text: op.y for op in texts(plan.ops) if op.text.startswith(("line", "refer"))}
    below = placed["diff_02.png"].y + 80
    assert captions["reference"] == below
    assert captions["line 0"] == below and captions["line 1"] == below + LINE
    assert plan.height == below + 2 * LINE + MARGIN


def test_a_wrapped_sheet_with_difference_images_keeps_each_band_whole() -> None:
    sheet = one_row(6)
    files = tuple(t.file for t in sheet.tiles)

    plan = plan_sheet(sheet, (100, 80), measure, LINE, diff_cells(files))

    placed = {t.file: t for t in tiles(plan.ops)}
    band = LINE + PAD + 80 + GAP + 80 + 2 * LINE
    assert placed["cell_05.png"].y - placed["cell_01.png"].y == band + 2 * GAP
    assert placed["diff_05.png"].y - placed["cell_05.png"].y == 80 + GAP
    assert plan.height == MARGIN + LINE + 4 + 2 * band + 2 * GAP + MARGIN


def test_a_caption_wider_than_its_column_is_shortened() -> None:
    sheet = one_row(2)
    long = (DiffCell(cell="cell_02.png", file=None, captions=("x" * 100,)),)

    plan = plan_sheet(sheet, (50, 50), measure, LINE, long)

    shown = [op.text for op in texts(plan.ops) if op.text.startswith("x")]
    assert shown and measure(shown[0]) <= 50 and shown[0].endswith("...")


def test_difference_images_of_cells_that_are_not_on_the_sheet_are_ignored() -> None:
    plan = plan_sheet(one_row(2), (50, 50), measure, LINE, diff_cells(("cell_09.png",)))

    assert [t.file for t in tiles(plan.ops)] == ["cell_01.png", "cell_02.png"]
    assert plan.height == MARGIN + LINE + 4 + LINE + PAD + 50 + (GAP + 50 + LINE) + MARGIN


def test_a_diff_image_has_a_one_pixel_frame_around_it_and_the_reference_has_none() -> None:
    sheet = one_row(3)
    files = tuple(t.file for t in sheet.tiles)

    plan = plan_sheet(sheet, (100, 80), measure, LINE, diff_cells(files))

    placed = {t.file: t for t in tiles(plan.ops)}
    frames = [op for op in plan.ops if isinstance(op, FrameOp)]
    expected = [
        FrameOp(placed[name].x - 1, placed[name].y - 1, 102, 82)
        for name in ("diff_02.png", "diff_03.png")
    ]
    assert frames == expected


def test_a_grid_with_only_an_x_axis_of_more_than_four_values_is_wrapped_like_blocks() -> None:
    base = generation_request({"checkpoint": Path("/m/a.safetensors"), "blocks": 28, "prompt": "p"})
    axes = (parse_axis("x", "seed=1,2,3,4,5,6"),)
    job = sheet_job_of(base, axes, expand_cells(base, axes, {}), Path("/g"))

    plan = plan_sheet(job.sheets[0], (100, 80), measure, LINE)

    placed = tiles(plan.ops)
    assert len(placed) == 6
    assert [t.y == placed[0].y for t in placed] == [True] * 4 + [False] * 2
    assert placed[4].x == placed[0].x and placed[5].x == placed[1].x
