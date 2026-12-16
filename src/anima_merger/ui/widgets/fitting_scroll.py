"""A scroll area that scrolls only when its widget no longer fits at its minimum size (M5r3).

A plain QScrollArea sizes a widget by its preferred height, so it shows a scroll bar even when
the widget could shrink and fit. Here the widget sits in a holder without a layout that tells the
area only the least height the widget needs at the width it is given: its layout's minimum at
that width, where wrapped labels take as many lines as they need. The area scrolls up and down
below that height, never sideways, and follows the widget when its minimum or its text changes.
The widget is reparented into the holder: do not reparent it afterwards.
"""

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QSize, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QFrame, QScrollArea, QSizePolicy, QWidget

# Changes that can move the widget's minimum size or the scroll bar's width.
_WATCHED = frozenset(
    {
        QEvent.Type.LayoutRequest,
        QEvent.Type.FontChange,
        QEvent.Type.StyleChange,
        QEvent.Type.Show,
    }
)


def _least(widget: QWidget) -> QSize:
    """The smallest size the widget accepts: its layout's minimum or the minimum set on it."""
    return widget.minimumSizeHint().expandedTo(widget.minimumSize())


class _Holder(QWidget):
    def __init__(self, widget: QWidget, area: QScrollArea) -> None:
        super().__init__()
        self._widget = widget
        self._area = area
        widget.setParent(self)
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)  # the area then asks heightForWidth at its own width
        self.setSizePolicy(policy)
        widget.installEventFilter(self)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        return _least(self._widget)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        return _least(self._widget)

    def hasHeightForWidth(self) -> bool:  # noqa: N802 - Qt's name
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802 - Qt's name
        """The least height at `width`: wrapped labels counted with all their lines."""
        least = _least(self._widget).height()
        layout = self._widget.layout()
        if layout is not None and layout.hasHeightForWidth():
            return max(least, layout.totalMinimumHeightForWidth(width))
        return least

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._widget.setGeometry(self.rect())

    def event(self, event: QEvent) -> bool:
        # A minimum set on the widget itself (setMinimumWidth) is announced to its parent, here.
        # This settles: refresh() asks the area to lay out again, which only resizes the holder,
        # and a minimum width set to the value it already has posts nothing.
        if event.type() == QEvent.Type.LayoutRequest:
            self.refresh()
        return super().event(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt's name
        if watched is self._widget and event.type() in _WATCHED:
            self.refresh()
        return super().eventFilter(watched, event)

    def refresh(self) -> None:
        """Take the widget's current minimum and let the area size and scroll again."""
        self.updateGeometry()
        bar = self._area.verticalScrollBar().sizeHint().width()
        self._area.setMinimumWidth(_least(self._widget).width() + bar)
        # The area recomputes its scroll range (and the holder's size) on a layout request.
        QCoreApplication.postEvent(self._area, QEvent(QEvent.Type.LayoutRequest))


def fitting_scroll_area(widget: QWidget) -> QScrollArea:
    """`widget` in a frameless scroll area, at least as wide as the widget's minimum and a
    scroll bar."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    holder = _Holder(widget, area)
    area.setWidget(holder)
    area.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
    holder.refresh()
    return area
