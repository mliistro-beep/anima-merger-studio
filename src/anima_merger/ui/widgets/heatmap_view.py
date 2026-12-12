"""Draws a `heatmap.model.Heatmap` by hand: blocks as columns, parts as rows, a colour per level,
block numbers, the legend with the scale kind and the reliability, and a tooltip per cell.

What is drawn and where comes from `heatmap/view.py` (colours, geometry, words); this widget only
paints it, so it scales with its size. All the text is drawn as typed, never as markup.
"""

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QHelpEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from anima_merger.heatmap.build_common import ALL_PART
from anima_merger.heatmap.levels import DIVERGING_STEPS, LEVELS
from anima_merger.heatmap.model import Heatmap, Mode
from anima_merger.heatmap.render import MISSING, plain
from anima_merger.heatmap.view import (
    GridLayout,
    cell_at,
    cell_color,
    cell_fill,
    cell_rect,
    grid_layout,
    legend_lines,
    number_box,
    number_step,
    plan_vertical,
    swatch_rects,
    tooltip_html,
    tooltip_text,
)
from anima_merger.i18n import N_, t

_MARGIN = 6
_GAP = 6
_MIN_CELL_FOR_TEXT = 14  # a cell this wide or more may hold the "no data" mark
_PREFERRED_CELL = 18
_EMPTY_TEXT = N_("No map to show yet.")
_LABEL_SHARE = 3  # the labels of the rows take at most this fraction of the width
_SWATCH = 14
_NUMBER_WIDTH_PX = 18.0
_LABEL_PAD = 4  # fractional font metrics: a label exactly as wide as its room may be cut


@dataclass(frozen=True)
class _Frame:
    """Where each part is, for one size of the widget. A short widget has no room for the
    legend: `legend` is then None and `swatches` empty."""

    title: QRect
    grid: GridLayout
    legend: QRect | None
    swatches: tuple[QRect, ...]


class HeatmapView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._heatmap: Heatmap | None = None
        self._cache: tuple[tuple[int, int, QFont], _Frame] | None = None  # for one size and map
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAccessibleName(t("Heat map per block"))

    def heatmap(self) -> Heatmap | None:
        return self._heatmap

    def set_heatmap(self, heatmap: Heatmap | None) -> None:
        self._heatmap = heatmap
        self._cache = None
        self.updateGeometry()
        self.update()

    def legend_lines(self) -> tuple[str, ...]:
        """The sentences of the legend (the same that are drawn), for a page that shows them."""
        return () if self._heatmap is None else legend_lines(self._heatmap)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        blocks = 28 if self._heatmap is None else self._heatmap.blocks
        rows = 1 if self._heatmap is None else len(self._heatmap.rows)
        return QSize(120 + blocks * _PREFERRED_CELL, 120 + rows * 30 + 100)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(160, 100)

    # -- geometry -------------------------------------------------------------------------

    def _fonts(self) -> tuple[QFont, QFont]:
        normal = self.font()
        bold = QFont(normal)
        bold.setBold(True)
        return normal, bold

    def _frame(self) -> _Frame | None:
        """The geometry for the current size, font and map, worked out once and kept (a paint
        or a mouse move at the same size does not redo it)."""
        if self._heatmap is None:
            return None
        key = (self.width(), self.height(), self.font())
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, self._compute_frame(self._heatmap))
        return self._cache[1]

    def _compute_frame(self, heatmap: Heatmap) -> _Frame:
        normal, bold = self._fonts()
        metrics, bold_metrics = QFontMetrics(normal), QFontMetrics(bold)
        width, height = self.width(), self.height()
        inner = max(1, width - 2 * _MARGIN)
        title = QRect(_MARGIN, _MARGIN, inner, bold_metrics.height())
        legend_text = "\n".join(legend_lines(heatmap))
        legend_height = metrics.boundingRect(
            0, 0, inner, 10_000, int(Qt.TextFlag.TextWordWrap), legend_text
        ).height()
        label_width = min(
            max(
                (metrics.horizontalAdvance(self._label(row.part)) for row in heatmap.rows),
                default=0,
            )
            + _GAP
            + _LABEL_PAD,
            width // _LABEL_SHARE,
        )
        grid_top = title.bottom() + _GAP + _MARGIN
        header_height = metrics.height() + 2
        plan = plan_vertical(
            height=height,
            grid_top=grid_top,
            legend_height=legend_height,
            rows=len(heatmap.rows),
            header_height=header_height,
            margin=_MARGIN,
            gap=_GAP,
            swatch=_SWATCH,
        )
        grid = grid_layout(
            heatmap, inner, plan.grid_height, label_width=label_width, header_height=header_height
        )
        grid = GridLayout(
            grid.columns,
            grid.rows,
            grid.left + _MARGIN,
            grid.top + grid_top,
            grid.cell_width,
            grid.cell_height,
        )
        if not plan.show_legend:
            return _Frame(title, grid, None, ())
        grid_bottom = int(grid.top + grid.rows * grid.cell_height)
        swatch_top = grid_bottom + _GAP
        count = _swatch_count(heatmap.mode)
        swatches = tuple(
            QRect(x, y, w, h)
            for x, y, w, h in swatch_rects(
                count=count, left=_MARGIN, top=swatch_top, width=inner, size=_SWATCH, gap=2
            )
        )
        legend = QRect(_MARGIN, swatch_top + _SWATCH + _GAP, inner, legend_height)
        return _Frame(title, grid, legend, swatches)

    @staticmethod
    def _label(part: str | None) -> str:
        return t("all") if part is None or part == ALL_PART else plain(part)

    @staticmethod
    def label_room(layout: GridLayout) -> int:
        """How wide the name of a row may be, in pixels, before it is cut with "..."."""
        return int(layout.left - _MARGIN - _GAP)

    def grid_layout(self) -> GridLayout | None:
        """The grid as it is drawn now (None without a map): where the cells are, in pixels."""
        frame = self._frame()
        return None if frame is None else frame.grid

    # -- tooltip ----------------------------------------------------------------------------

    def tooltip_at(self, point: QPoint) -> str | None:
        """The tooltip of the cell under a point of the widget, None outside the cells."""
        frame = self._frame()
        if frame is None or self._heatmap is None:
            return None
        found = cell_at(frame.grid, point.x(), point.y())
        return None if found is None else tooltip_text(self._heatmap, *found)

    @staticmethod
    def tooltip_html(escaped: str) -> str:
        """What is handed to Qt for a tooltip text: rich text, so that its escapes show as typed."""
        return tooltip_html(escaped)

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.ToolTip and isinstance(event, QHelpEvent):
            text = self.tooltip_at(event.pos())
            if text is None:
                QToolTip.hideText()
                event.ignore()
            else:
                QToolTip.showText(event.globalPos(), self.tooltip_html(text), self)
            return True
        return super().event(event)

    # -- painting ---------------------------------------------------------------------------

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), self.palette().window())
            frame = self._frame()
            if frame is None or self._heatmap is None:
                painter.setPen(self.palette().windowText().color())
                painter.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter), t(_EMPTY_TEXT))
                return
            self._paint_title(painter, frame, self._heatmap)
            self._paint_grid(painter, frame.grid, self._heatmap)
            self._paint_swatches(painter, frame.swatches, self._heatmap.mode)
            if frame.legend is not None:
                painter.setPen(self.palette().windowText().color())
                painter.drawText(
                    frame.legend,
                    int(Qt.TextFlag.TextWordWrap),
                    "\n".join(legend_lines(self._heatmap)),
                )
        finally:
            painter.end()

    def _paint_title(self, painter: QPainter, frame: _Frame, heatmap: Heatmap) -> None:
        painter.setFont(self._fonts()[1])
        painter.setPen(self.palette().windowText().color())
        text = f"{plain(heatmap.title)} ({plain(heatmap.unit)})"
        elided = QFontMetrics(painter.font()).elidedText(
            text, Qt.TextElideMode.ElideRight, frame.title.width()
        )
        painter.drawText(frame.title, int(Qt.AlignmentFlag.AlignLeft), elided)
        painter.setFont(self._fonts()[0])

    def _paint_grid(self, painter: QPainter, layout: GridLayout, heatmap: Heatmap) -> None:
        metrics = painter.fontMetrics()
        text_color = self.palette().windowText().color()
        painter.setPen(text_color)
        for index, row in enumerate(heatmap.rows):
            _, y, _, height = cell_rect(layout, index, 0)
            painter.drawText(
                QRectF(_MARGIN, y, layout.left - _MARGIN - _GAP, height),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                metrics.elidedText(
                    self._label(row.part), Qt.TextElideMode.ElideRight, self.label_room(layout)
                ),
            )
        step = number_step(layout.cell_width, _NUMBER_WIDTH_PX)
        for block in range(0, heatmap.blocks, step):
            text = str(block)
            x, width = number_box(layout, block, text_width=metrics.horizontalAdvance(text))
            painter.drawText(
                QRectF(x, layout.top - metrics.height() - 2, width, metrics.height()),
                int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter),
                text,
            )
        for r, levels in enumerate(heatmap.levels()):
            for block, level in enumerate(levels):
                self._paint_cell(painter, layout, r, block, level, heatmap.mode)

    def _paint_cell(
        self,
        painter: QPainter,
        layout: GridLayout,
        row: int,
        block: int,
        level: int | None,
        mode: Mode,
    ) -> None:
        x, y, width, height = cell_rect(layout, row, block)
        rect = QRectF(x, y, width, height)
        if level is None:
            painter.fillRect(rect, self.palette().base())
            painter.setPen(QPen(self.palette().mid().color()))
            painter.drawRect(rect.adjusted(0, 0, -1, -1))
            if width >= _MIN_CELL_FOR_TEXT:
                painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), MISSING * 2)
            return
        color = cell_color(mode, level)
        painter.fillRect(QRect(*cell_fill(layout, row, block)), QColor(*color))

    def _paint_swatches(self, painter: QPainter, swatches: tuple[QRect, ...], mode: Mode) -> None:
        for rect, level in zip(swatches, _swatch_levels(mode), strict=False):
            painter.fillRect(rect, QColor(*cell_color(mode, level)))


def _swatch_levels(mode: Mode) -> range:
    if mode is Mode.SINGLE:
        return range(LEVELS)
    return range(-DIVERGING_STEPS, DIVERGING_STEPS + 1)


def _swatch_count(mode: Mode) -> int:
    return len(_swatch_levels(mode))
