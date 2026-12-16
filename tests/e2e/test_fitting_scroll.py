"""The scroll area that scrolls only below the minimum size of its widget (M5r3)."""

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QLineEdit, QScrollArea, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from anima_merger.ui.widgets.fitting_scroll import fitting_scroll_area


def wrapped_page() -> tuple[QWidget, QLabel]:
    """A widget whose wrapping label makes its preferred height much larger than its minimum."""
    page = QWidget()
    layout = QVBoxLayout(page)
    label = QLabel("word " * 400)
    label.setWordWrap(True)
    layout.addWidget(label)
    filler = QWidget()
    filler.setMinimumHeight(100)
    layout.addWidget(filler)
    return page, label


def shown(qtbot: QtBot, area: QScrollArea, width: int, height: int) -> QScrollArea:
    qtbot.addWidget(area)
    area.resize(width, height)
    area.show()
    qtbot.wait(20)
    return area


def test_it_does_not_scroll_while_the_widget_fits_at_its_minimum(qtbot: QtBot) -> None:
    page, _ = wrapped_page()
    layout = page.layout()
    assert layout is not None
    needed = layout.totalMinimumHeightForWidth(600 - 20)  # wrapped at the width it will have
    area = shown(qtbot, fitting_scroll_area(page), 600, needed + 20)

    assert area.verticalScrollBar().maximum() == 0
    assert page.height() >= page.minimumSizeHint().height()


def test_it_scrolls_up_and_down_below_the_minimum_never_sideways(qtbot: QtBot) -> None:
    page, _ = wrapped_page()
    area = shown(qtbot, fitting_scroll_area(page), 600, 60)

    assert area.verticalScrollBar().maximum() > 0
    assert area.horizontalScrollBar().maximum() == 0


def test_it_is_as_wide_as_the_widget_and_a_scroll_bar(qtbot: QtBot) -> None:
    page, _ = wrapped_page()
    page.setMinimumWidth(300)

    area = fitting_scroll_area(page)

    assert area.minimumWidth() == 300 + area.verticalScrollBar().sizeHint().width()


def test_a_narrow_area_scrolls_to_wrapped_text_instead_of_cutting_it(qtbot: QtBot) -> None:
    page, label = wrapped_page()
    area = shown(qtbot, fitting_scroll_area(page), 300, 250)

    assert label.height() >= label.heightForWidth(label.width())
    assert area.verticalScrollBar().maximum() > 0


def test_a_wider_minimum_later_widens_the_area(qtbot: QtBot) -> None:
    page, _ = wrapped_page()
    area = shown(qtbot, fitting_scroll_area(page), 600, 400)

    page.setMinimumWidth(900)
    qtbot.waitUntil(lambda: area.minimumWidth() >= 900)

    assert area.minimumWidth() == 900 + area.verticalScrollBar().sizeHint().width()


def test_longer_text_moves_the_scroll_range(qtbot: QtBot) -> None:
    page, label = wrapped_page()
    label.setText("word")
    area = shown(qtbot, fitting_scroll_area(page), 600, 400)
    assert area.verticalScrollBar().maximum() == 0

    label.setText("word " * 2000)

    qtbot.waitUntil(lambda: area.verticalScrollBar().maximum() > 0)
    assert label.height() >= label.heightForWidth(label.width())


def test_tab_to_a_field_below_the_fold_scrolls_it_into_view(qtbot: QtBot) -> None:
    page, _ = wrapped_page()
    top, bottom = QLineEdit(), QLineEdit()
    layout = page.layout()
    assert isinstance(layout, QVBoxLayout)
    layout.insertWidget(0, top)
    layout.addWidget(bottom)
    area = shown(qtbot, fitting_scroll_area(page), 300, 200)
    area.activateWindow()
    qtbot.waitUntil(area.isActiveWindow)
    top.setFocus()

    QTest.keyClick(top, Qt.Key.Key_Tab)

    qtbot.waitUntil(bottom.hasFocus)
    assert area.verticalScrollBar().value() > 0
    assert not bottom.visibleRegion().isEmpty()


def test_a_widget_that_grows_is_given_its_new_minimum(qtbot: QtBot) -> None:
    page, _ = wrapped_page()
    area = shown(qtbot, fitting_scroll_area(page), 600, 400)
    filler = QWidget()
    filler.setMinimumHeight(900)

    layout = page.layout()
    assert layout is not None
    layout.addWidget(filler)

    qtbot.waitUntil(lambda: page.height() >= 900)
    assert area.verticalScrollBar().maximum() >= page.height() - area.viewport().height()


class _LayoutRequests(QObject):
    """Counts the layout requests that reach the widgets it watches."""

    def __init__(self) -> None:
        super().__init__()
        self.count = 0

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt's name
        if event.type() == QEvent.Type.LayoutRequest:
            self.count += 1
        return False


def test_the_layout_settles_after_it_is_shown(qtbot: QtBot) -> None:
    page, _ = wrapped_page()
    area = shown(qtbot, fitting_scroll_area(page), 300, 250)
    counter = _LayoutRequests()
    holder = area.widget()
    assert holder is not None
    for watched in (page, holder, area, area.viewport()):
        watched.installEventFilter(counter)
    area.resize(320, 250)

    qtbot.wait(300)

    assert counter.count <= 8  # a few after the resize, not a never-ending stream
