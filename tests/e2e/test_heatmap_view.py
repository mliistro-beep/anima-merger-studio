"""The heat map widget: tooltips, painting at several sizes, both modes."""

import pytest
from PySide6.QtCore import QEvent, QPoint
from PySide6.QtGui import QHelpEvent, QImage
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from anima_merger.heatmap import Heatmap, HeatRow, Mode, Reading
from anima_merger.heatmap.view import GridLayout, grid_layout
from anima_merger.ui.widgets.heatmap_view import HeatmapView

SIZES = [(1, 1), (60, 40), (200, 120), (640, 360), (1400, 800)]


def single(blocks: int = 28) -> Heatmap:
    values = tuple(None if b == 3 else b / blocks for b in range(blocks))
    return Heatmap(
        "Weight norm per block",
        "norm",
        Mode.SINGLE,
        blocks,
        (HeatRow("self_attn", values), HeatRow("mlp", tuple(reversed(values)))),
        "certo",
        reading=Reading("style may live here", "probabile"),
        notes=("a note",),
    )


def comparison(blocks: int = 40) -> Heatmap:
    values = tuple((b - blocks / 2) / blocks for b in range(blocks))
    return Heatmap(
        "Energy A against B",
        "share",
        Mode.COMPARISON,
        blocks,
        (HeatRow(None, values),),
        "certo",
        label_a="LoRA 1",
        label_b="LoRA 2",
    )


def make(qtbot: QtBot, heatmap: Heatmap | None, size: tuple[int, int] = (640, 360)) -> HeatmapView:
    widget = HeatmapView()
    qtbot.addWidget(widget)
    widget.set_heatmap(heatmap)
    widget.resize(*size)
    widget.show()
    return widget


def colors_in(image: QImage) -> int:
    seen = set()
    for x in range(0, image.width(), max(1, image.width() // 40)):
        for y in range(0, image.height(), max(1, image.height() // 40)):
            seen.add(image.pixel(x, y))
    return len(seen)


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("builder", [single, comparison, lambda: single(52)])
def test_painting_at_any_size_gives_a_picture_without_errors(
    qtbot: QtBot, size: tuple[int, int], builder: object
) -> None:
    widget = make(qtbot, builder(), size)  # type: ignore[operator]

    image = widget.grab().toImage()

    assert (image.width(), image.height()) == size
    if size[0] >= 200:
        assert colors_in(image) > 3  # more than the background: the cells have colours


def test_the_picture_shows_different_colours_for_different_levels(qtbot: QtBot) -> None:
    widget = make(qtbot, single(), (800, 400))
    layout = widget.grid_layout()
    assert layout is not None
    first = (
        widget.grab()
        .toImage()
        .pixelColor(
            int(layout.left + layout.cell_width * 1.5), int(layout.top + layout.cell_height / 2)
        )
    )
    last = (
        widget.grab()
        .toImage()
        .pixelColor(
            int(layout.left + layout.cell_width * 27.5), int(layout.top + layout.cell_height / 2)
        )
    )

    assert first != last


def test_an_empty_widget_paints_a_hint_and_has_no_tooltip(qtbot: QtBot) -> None:
    widget = make(qtbot, None)

    assert widget.grab().toImage().width() == 640
    assert widget.tooltip_at(QPoint(100, 100)) is None
    assert widget.grid_layout() is None


def test_the_tooltip_of_a_cell_names_block_part_value_and_unit(qtbot: QtBot) -> None:
    widget = make(qtbot, single(), (800, 400))
    layout = widget.grid_layout()
    assert layout is not None
    point = QPoint(int(layout.left + layout.cell_width * 10.5), int(layout.top + 5))

    text = widget.tooltip_at(point)

    assert text is not None
    assert text.startswith("Block 10, self_attn: ")
    assert text.endswith("(norm)")


def test_a_block_with_no_data_says_so(qtbot: QtBot) -> None:
    widget = make(qtbot, single(), (800, 400))
    layout = widget.grid_layout()
    assert layout is not None

    text = widget.tooltip_at(
        QPoint(int(layout.left + layout.cell_width * 3.5), int(layout.top + 5))
    )

    assert text is not None and "no data" in text


def test_no_tooltip_outside_the_cells(qtbot: QtBot) -> None:
    widget = make(qtbot, single(), (800, 400))

    assert widget.tooltip_at(QPoint(2, 2)) is None
    assert widget.tooltip_at(QPoint(799, 399)) is None


def test_the_tooltip_of_a_comparison_names_the_side(qtbot: QtBot) -> None:
    widget = make(qtbot, comparison(), (800, 400))
    layout = widget.grid_layout()
    assert layout is not None

    low = widget.tooltip_at(QPoint(int(layout.left + 2), int(layout.top + 5)))
    high = widget.tooltip_at(
        QPoint(int(layout.left + layout.cell_width * 39.5), int(layout.top + 5))
    )

    assert low is not None and "more in LoRA 2" in low
    assert high is not None and "more in LoRA 1" in high


def test_a_real_tooltip_event_is_handled(qtbot: QtBot) -> None:
    widget = make(qtbot, single(), (800, 400))
    layout = widget.grid_layout()
    assert layout is not None
    local = QPoint(int(layout.left + layout.cell_width * 2.5), int(layout.top + 5))
    inside = QHelpEvent(QEvent.Type.ToolTip, local, widget.mapToGlobal(local))
    outside = QHelpEvent(QEvent.Type.ToolTip, QPoint(1, 1), widget.mapToGlobal(QPoint(1, 1)))

    assert QApplication.sendEvent(widget, inside)
    assert QApplication.sendEvent(widget, outside)


def test_the_legend_lines_are_available_for_the_page(qtbot: QtBot) -> None:
    widget = make(qtbot, single())

    lines = widget.legend_lines()

    assert any("Open scale" in line for line in lines)
    assert any("certo" in line for line in lines)


def test_the_view_grows_with_its_data_and_asks_for_room(qtbot: QtBot) -> None:
    widget = make(qtbot, single(52))

    assert widget.sizeHint().width() >= 52 * 8
    assert widget.minimumSizeHint().width() > 0
    assert widget.accessibleName()


def test_changing_the_map_repaints_with_the_new_one(qtbot: QtBot) -> None:
    widget = make(qtbot, single(), (800, 400))
    before = widget.grab().toImage()

    widget.set_heatmap(comparison())
    after = widget.grab().toImage()

    assert before != after
    shown = widget.heatmap()
    assert shown is not None and shown.mode is Mode.COMPARISON


def tiny_swatch_rows(widget: HeatmapView) -> list[tuple[int, int]]:
    """Pixel columns (first, last) that hold legend swatches on the grabbed picture."""
    frame = widget._frame()
    assert frame is not None and frame.swatches
    return [(rect.left(), rect.right()) for rect in frame.swatches]


def test_the_swatches_never_leave_the_widget_even_when_it_is_narrow(qtbot: QtBot) -> None:
    for width in (80, 120, 200, 640):
        widget = make(qtbot, comparison(), (width, 500))

        swatches = tiny_swatch_rows(widget)

        assert len(swatches) == 2 * 4 + 1 or len(swatches) > 3
        assert all(first >= 0 and last < width for first, last in swatches)


def test_on_a_short_widget_the_grid_does_not_overlap_the_legend(qtbot: QtBot) -> None:
    for height in (60, 100, 140, 200, 360, 800):
        widget = make(qtbot, single(), (640, height))
        frame = widget._frame()
        assert frame is not None
        layout = frame.grid
        grid_bottom = layout.top + layout.rows * layout.cell_height

        if frame.legend is not None:
            assert frame.swatches
            assert grid_bottom <= frame.swatches[0].top()
            assert frame.swatches[0].bottom() <= frame.legend.top()
            assert frame.legend.bottom() <= height
        else:
            assert not frame.swatches
        assert widget.grab().toImage().height() == height


def test_a_very_short_widget_hides_the_legend_and_a_tall_one_shows_it(qtbot: QtBot) -> None:
    short = make(qtbot, single(), (640, 90))
    tall = make(qtbot, single(), (640, 700))

    short_frame, tall_frame = short._frame(), tall._frame()

    assert short_frame is not None and short_frame.legend is None
    assert tall_frame is not None and tall_frame.legend is not None


def test_the_tooltip_shows_a_part_name_that_looks_like_markup_literally(qtbot: QtBot) -> None:
    row = HeatRow("<b>x</b>", tuple(0.5 for _ in range(28)))
    heatmap = Heatmap("T", "norm", Mode.SINGLE, 28, (row,), "certo")
    widget = make(qtbot, heatmap, (800, 400))
    layout = widget.grid_layout()
    assert layout is not None

    text = widget.tooltip_at(QPoint(int(layout.left + 5), int(layout.top + 5)))

    assert text is not None and "<b>" not in text and "&lt;b&gt;x&lt;/b&gt;" in text
    assert widget.tooltip_html(text).startswith("<p")  # rich text, so the escapes show as typed


def test_the_geometry_is_worked_out_once_for_the_same_size_and_map(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.ui.widgets import heatmap_view as module

    calls: list[int] = []
    real = grid_layout

    def counting(*args: object, **kwargs: object) -> GridLayout:
        calls.append(1)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(module, "grid_layout", counting)
    widget = make(qtbot, single(), (640, 360))

    widget.grab()
    widget.grab()
    widget.grid_layout()
    once = len(calls)
    widget.resize(700, 360)
    widget.grid_layout()
    widget.set_heatmap(single())
    widget.grid_layout()

    assert once == 1
    assert len(calls) == 3  # a new size and a new map each work it out again


def test_a_row_name_that_fits_is_not_cut(qtbot: QtBot) -> None:
    from PySide6.QtGui import QFontMetrics

    view = HeatmapView()
    qtbot.addWidget(view)
    heatmap = Heatmap(
        "map",
        "%",
        Mode.SINGLE,
        28,
        (HeatRow("cross_attn", tuple(0.1 for _ in range(28))),),
        "certo",
    )
    view.set_heatmap(heatmap)
    view.resize(1100, 300)
    layout = view.grid_layout()
    assert layout is not None
    room = view.label_room(layout)
    assert QFontMetrics(view.font()).horizontalAdvance("cross_attn") <= room
