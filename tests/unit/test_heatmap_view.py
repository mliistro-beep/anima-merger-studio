"""The geometry, colours and words behind the heat map widget."""

import pytest

from anima_merger.heatmap import Heatmap, HeatRow, Mode
from anima_merger.heatmap.palette import DIVERGING, SEQUENTIAL
from anima_merger.heatmap.view import (
    GridLayout,
    cell_at,
    cell_color,
    cell_rect,
    grid_layout,
    legend_lines,
    number_step,
    tooltip_text,
)


def single(
    *, fixed: float | None = None, values: tuple[float | None, ...] = (0.0, 0.5, 1.0, None)
) -> Heatmap:
    return Heatmap(
        "Weight norm",
        "norm",
        Mode.SINGLE,
        len(values),
        (HeatRow("attention", values), HeatRow("mlp", tuple(reversed(values)))),
        "certo",
        fixed_maximum=fixed,
    )


def comparison() -> Heatmap:
    return Heatmap(
        "Energy A vs B",
        "share",
        Mode.COMPARISON,
        3,
        (HeatRow(None, (0.2, -0.4, 0.0)),),
        "probabile",
        label_a="first",
        label_b="second",
        notes=("careful",),
    )


# --- tooltip ----------------------------------------------------------------------------


def test_the_tooltip_gives_block_part_value_and_unit() -> None:
    assert tooltip_text(single(), 0, 1) == "Block 1, attention: 0.5 (norm)"


def test_the_tooltip_of_a_block_with_no_value_says_so() -> None:
    text = tooltip_text(single(), 0, 3)

    assert "no data" in text and "Block 3" in text and "attention" in text


def test_a_map_without_parts_says_all() -> None:
    assert tooltip_text(comparison(), 0, 0).startswith("Block 0, all: ")


def test_the_tooltip_of_a_comparison_says_which_side_has_more() -> None:
    assert "more in first" in tooltip_text(comparison(), 0, 0)
    assert "more in second" in tooltip_text(comparison(), 0, 1)
    assert "equal" in tooltip_text(comparison(), 0, 2)


def test_the_tooltip_shows_the_exact_value_with_enough_digits() -> None:
    heatmap = Heatmap("t", "u", Mode.SINGLE, 1, (HeatRow(None, (0.123456789,)),), "certo")

    assert "0.123457" in tooltip_text(heatmap, 0, 0)


def test_a_part_name_with_a_control_character_is_made_safe() -> None:
    heatmap = Heatmap("t", "u", Mode.SINGLE, 1, (HeatRow("a\x1bb", (1.0,)),), "certo")

    assert "\x1b" not in tooltip_text(heatmap, 0, 0)
    assert "&lt;U+001B&gt;" in tooltip_text(heatmap, 0, 0)  # made safe, then escaped


# --- colours ----------------------------------------------------------------------------


def test_single_levels_use_the_sequential_palette() -> None:
    assert cell_color(Mode.SINGLE, 0) == SEQUENTIAL[0]
    assert cell_color(Mode.SINGLE, 7) == SEQUENTIAL[7]


def test_comparison_levels_use_the_diverging_palette_around_the_middle() -> None:
    assert cell_color(Mode.COMPARISON, -4) == DIVERGING[0]
    assert cell_color(Mode.COMPARISON, 0) == DIVERGING[4]
    assert cell_color(Mode.COMPARISON, 4) == DIVERGING[8]


# --- legend -----------------------------------------------------------------------------


def test_an_open_scale_says_it_goes_to_the_largest_value() -> None:
    lines = legend_lines(single())

    assert any("open scale" in line.lower() and "largest value" in line for line in lines)
    assert any("certo" in line for line in lines)
    assert any("no data" in line and "··" in line for line in lines)


def test_a_fixed_scale_says_its_range() -> None:
    lines = legend_lines(single(fixed=1.0))

    assert any("fixed scale" in line.lower() and "0 to 1" in line for line in lines)


def test_no_missing_note_when_every_block_has_a_value() -> None:
    lines = legend_lines(single(values=(0.1, 0.2)))

    assert not any("no data" in line for line in lines)


def test_the_legend_of_a_comparison_names_the_sides_and_colours() -> None:
    lines = legend_lines(comparison())

    joined = "\n".join(lines)
    assert "blue" in joined and "orange" in joined
    assert "more in first" in joined and "more in second" in joined
    assert "probabile" in joined
    assert "careful" in joined


def test_a_reading_is_shown_with_its_label() -> None:
    from anima_merger.heatmap import Reading

    heatmap = Heatmap(
        "t",
        "u",
        Mode.SINGLE,
        1,
        (HeatRow(None, (1.0,)),),
        "certo",
        reading=Reading("style lives here", "probabile"),
    )

    assert any("style lives here" in line and "probabile" in line for line in legend_lines(heatmap))


def test_a_map_with_no_values_says_there_is_no_scale() -> None:
    heatmap = Heatmap("t", "u", Mode.SINGLE, 2, (HeatRow(None, (None, None)),), "certo")

    assert any("no scale" in line for line in legend_lines(heatmap))


def test_a_map_of_zeros_says_so() -> None:
    heatmap = Heatmap("t", "u", Mode.SINGLE, 2, (HeatRow(None, (0.0, 0.0)),), "certo")

    assert any("All the values are 0" in line for line in legend_lines(heatmap))


# --- geometry ---------------------------------------------------------------------------


def test_the_grid_fills_the_width_and_keeps_rows_in_their_cap() -> None:
    layout = grid_layout(single(), 400, 300, label_width=80, header_height=20)

    assert layout.columns == 4 and layout.rows == 2
    assert layout.left == 80 and layout.top == 20
    assert layout.cell_width == pytest.approx((400 - 80) / 4)
    assert layout.cell_height <= 40


def test_a_tiny_area_still_gives_a_cell_of_one_pixel() -> None:
    layout = grid_layout(single(), 10, 5, label_width=80, header_height=20)

    assert layout.cell_width >= 1 and layout.cell_height >= 1


def test_every_cell_is_found_at_its_centre_and_nothing_outside() -> None:
    layout = grid_layout(single(), 400, 300, label_width=80, header_height=20)

    for row in range(layout.rows):
        for block in range(layout.columns):
            x, y, w, h = cell_rect(layout, row, block)
            assert cell_at(layout, x + w / 2, y + h / 2) == (row, block)
    assert cell_at(layout, 10, 100) is None  # in the label column
    assert cell_at(layout, 200, 5) is None  # in the header
    assert cell_at(layout, 399.9, 20 + layout.cell_height * 2 + 5) is None  # under the grid
    assert cell_at(layout, 500, 30) is None  # right of the grid


def test_number_step_shows_every_number_when_there_is_room_and_fewer_when_not() -> None:
    assert number_step(30.0, 14) == 1
    assert number_step(5.0, 14) == 3
    assert number_step(0.5, 14) == 28


def test_a_layout_is_immutable() -> None:
    layout = grid_layout(single(), 400, 300, label_width=80, header_height=20)

    assert isinstance(layout, GridLayout)
    with pytest.raises(AttributeError):
        layout.left = 3  # type: ignore[misc]


# --- swatches, vertical plan, escaping ------------------------------------------------------


def test_the_swatches_fit_the_available_width_whatever_it_is() -> None:
    from anima_merger.heatmap.view import swatch_rects

    for width in (9, 40, 100, 300, 2000):
        rects = swatch_rects(count=9, left=6, top=0, width=width, size=14, gap=2)
        assert len(rects) == 9
        assert all(w >= 1 and x >= 6 and x + w <= 6 + width for x, _, w, _ in rects)
        assert all(a[0] + a[2] <= b[0] for a, b in zip(rects, rects[1:], strict=False))


def test_with_less_than_a_pixel_each_there_are_no_swatches() -> None:
    from anima_merger.heatmap.view import swatch_rects

    assert swatch_rects(count=9, left=6, top=0, width=5, size=14, gap=2) == ()
    assert swatch_rects(count=0, left=6, top=0, width=500, size=14, gap=2) == ()


def test_the_swatches_keep_their_size_when_there_is_room() -> None:
    from anima_merger.heatmap.view import swatch_rects

    rects = swatch_rects(count=4, left=0, top=3, width=500, size=14, gap=2)

    assert [r[2] for r in rects] == [14] * 4
    assert rects[1][0] == 16 and rects[0][1] == 3 and rects[0][3] == 14


def test_a_short_widget_gives_the_grid_all_the_height_and_drops_the_legend() -> None:
    from anima_merger.heatmap.view import plan_vertical

    roomy = plan_vertical(
        height=600, grid_top=30, legend_height=80, rows=2, header_height=16, margin=6, gap=6
    )
    short = plan_vertical(
        height=120, grid_top=30, legend_height=80, rows=2, header_height=16, margin=6, gap=6
    )

    assert roomy.show_legend and roomy.grid_height < 600 - 30
    assert not short.show_legend and short.grid_height == 120 - 30 - 6


def test_the_tooltip_shows_a_markup_looking_part_name_literally() -> None:
    row = HeatRow("<b>x</b> & y", tuple(0.5 for _ in range(4)))
    heatmap = Heatmap("T", "norm", Mode.SINGLE, 4, (row,), "certo")

    text = tooltip_text(heatmap, 0, 1)

    assert "<b>" not in text and "&lt;b&gt;x&lt;/b&gt; &amp; y" in text


def test_the_tooltip_is_handed_to_qt_as_a_rich_paragraph() -> None:
    from anima_merger.heatmap.view import tooltip_html

    text = tooltip_html("a &lt;b&gt; c")

    assert text.startswith("<p") and text.endswith("</p>") and "a &lt;b&gt; c" in text


@pytest.mark.parametrize("width", [300.0, 777.0, 1100.0, 1333.3])
@pytest.mark.parametrize("blocks", [28, 40, 52])
def test_cells_sit_on_whole_pixels_side_by_side_with_no_hole(width: float, blocks: int) -> None:
    from anima_merger.heatmap.view import cell_pixels

    heatmap = single(values=tuple(0.5 for _ in range(blocks)))
    layout = grid_layout(heatmap, width, 100.0, label_width=40.0, header_height=10.0)
    edges = [cell_pixels(layout, 0, block) for block in range(blocks)]
    for (x, _, w, _), (next_x, _, _, _) in zip(edges, edges[1:], strict=False):
        assert x + w == next_x  # each cell ends where the next one starts
    assert all(isinstance(v, int) for cell in edges for v in cell)


def test_a_cell_leaves_one_pixel_of_border_when_it_is_wide_enough() -> None:
    from anima_merger.heatmap.view import cell_fill, cell_pixels

    layout = GridLayout(28, 2, 40.0, 10.0, 20.0, 18.0)
    x, y, w, h = cell_pixels(layout, 1, 3)
    assert cell_fill(layout, 1, 3) == (x, y, w - 1, h - 1)
    narrow = GridLayout(28, 2, 40.0, 10.0, 2.5, 18.0)
    assert cell_fill(narrow, 0, 3) == cell_pixels(narrow, 0, 3)  # too narrow for a border


def test_the_number_of_a_block_is_centred_on_its_cell() -> None:
    from anima_merger.heatmap.view import number_box

    layout = GridLayout(28, 1, 40.0, 30.0, 20.0, 18.0)
    x, w = number_box(layout, 5, text_width=14)
    cell_x, _, cell_w, _ = cell_rect(layout, 0, 5)
    assert x + w / 2 == pytest.approx(cell_x + cell_w / 2)
    assert w == 14
