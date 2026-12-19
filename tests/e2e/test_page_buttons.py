"""The pages of the sidebar as buttons, in groups (M5r1): one button per page, the one of the page
shown is pressed, the arrow keys move between them, the group titles follow the language."""

from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLabel, QToolButton
from pytestqt.qtbot import QtBot

from anima_merger.i18n import set_language
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.pages import PAGES, PageSpec
from anima_merger.ui.widgets.page_buttons import PageButtons

from .conftest import MakeWindow

GROUPS = ["Models", "Checks", "Archive"]


def group_titles(buttons: PageButtons) -> list[str]:
    return [label.text() for label in buttons.findChildren(QLabel)]


def pressed(buttons: PageButtons) -> list[int]:
    return [row for row in range(buttons.count()) if buttons.button(row).isChecked()]


def test_every_page_has_a_button_with_its_title(window: MainWindow) -> None:
    buttons = window.sidebar

    assert isinstance(buttons, PageButtons)
    assert buttons.count() == len(PAGES)
    assert all(isinstance(buttons.button(row), QToolButton) for row in range(buttons.count()))
    assert window.stack.count() == buttons.count()


def test_the_pages_are_in_groups_with_settings_alone_at_the_end(window: MainWindow) -> None:
    assert group_titles(window.sidebar) == GROUPS
    assert [spec.key for spec in PAGES if not spec.group] == ["settings"]
    assert PAGES[-1].key == "settings"


def test_convert_is_with_the_other_operations_on_models(window: MainWindow) -> None:
    models = [spec.key for spec in PAGES if spec.group == "Models"]

    assert models == ["merge", "bake", "lora-merge", "lora-resize", "extract", "convert"]


def test_the_group_titles_are_in_italian(make_window: MakeWindow) -> None:
    set_language("it")

    window = make_window()

    assert group_titles(window.sidebar) == ["Modelli", "Controlli", "Archivio"]


def test_only_the_button_of_the_page_shown_is_pressed(window: MainWindow) -> None:
    window.show_page("library")

    row = [spec.key for spec in PAGES].index("library")
    assert pressed(window.sidebar) == [row]
    assert window.sidebar.currentRow() == row


def test_a_click_on_a_button_shows_its_page(window: MainWindow, qtbot: QtBot) -> None:
    row = [spec.key for spec in PAGES].index("queue")

    QTest.mouseClick(window.sidebar.button(row), Qt.MouseButton.LeftButton)

    assert window.stack.currentWidget() is window.queue_page
    assert pressed(window.sidebar) == [row]


def test_a_click_on_the_pressed_button_keeps_it_pressed(window: MainWindow, qtbot: QtBot) -> None:
    window.show_page("merge")

    QTest.mouseClick(window.sidebar.button(0), Qt.MouseButton.LeftButton)

    assert pressed(window.sidebar) == [0]


def test_the_arrow_keys_move_between_the_pages(window: MainWindow) -> None:
    window.show_page("merge")

    QTest.keyClick(window.sidebar.button(0), Qt.Key.Key_Down)
    assert window.sidebar.currentRow() == 1
    assert window.focusWidget() is window.sidebar.button(1)

    QTest.keyClick(window.sidebar.button(1), Qt.Key.Key_Up)
    assert window.sidebar.currentRow() == 0
    assert window.focusWidget() is window.sidebar.button(0)


def test_the_arrow_keys_follow_the_order_of_the_pages_not_the_screen(window: MainWindow) -> None:
    window.show_page("merge")
    window.sidebar.button(1).hide()  # Qt's own search by position would pass over it

    QTest.keyClick(window.sidebar.button(0), Qt.Key.Key_Down)

    assert window.sidebar.currentRow() == 1


def test_the_arrow_keys_work_on_the_sidebar_itself(window: MainWindow) -> None:
    window.show_page("history")
    row = window.sidebar.currentRow()

    QTest.keyClick(window.sidebar, Qt.Key.Key_Down)

    assert window.sidebar.currentRow() == row + 1


def test_the_arrow_keys_stop_at_the_ends(window: MainWindow) -> None:
    last = window.sidebar.count() - 1
    window.show_page("merge")

    QTest.keyClick(window.sidebar.button(0), Qt.Key.Key_Up)
    assert window.sidebar.currentRow() == 0

    window.show_page("settings")
    QTest.keyClick(window.sidebar.button(last), Qt.Key.Key_Down)
    assert window.sidebar.currentRow() == last


def test_a_page_shown_by_the_app_scrolls_its_button_into_view(
    window: MainWindow, qtbot: QtBot
) -> None:
    window.resize(700, 300)
    qtbot.wait(50)

    window.show_page("settings")
    qtbot.wait(50)

    assert window.sidebar.verticalScrollBar().value() > 0


def test_a_change_is_told_once_and_a_wrong_row_is_ignored(qtbot: QtBot) -> None:
    buttons = PageButtons()
    qtbot.addWidget(buttons)
    buttons.add_page("One", "First.", "")
    buttons.add_page("Two", "Second.", "")
    told: list[int] = []
    buttons.currentRowChanged.connect(told.append)

    buttons.setCurrentRow(1)
    buttons.setCurrentRow(1)
    buttons.setCurrentRow(5)
    buttons.setCurrentRow(-1)

    assert told == [1]
    assert buttons.currentRow() == 1


def test_a_remembered_page_that_moved_is_shown_again(
    make_window: MakeWindow, store: QSettings
) -> None:
    store.setValue("window/last_page", "convert")

    window = make_window()

    assert window.sidebar.currentRow() == [spec.key for spec in PAGES].index("convert")
    assert window.current_page_title() == "Convert and remap"


def test_each_button_is_named_for_screen_readers(window: MainWindow) -> None:
    for row, spec in enumerate(PAGES):
        button = window.sidebar.button(row)
        assert button.accessibleName() == button.text()
        assert button.toolTip() == button.accessibleDescription() != ""
        assert spec.title


def test_pages_without_a_group_need_no_title(qtbot: QtBot) -> None:
    buttons = PageButtons()
    qtbot.addWidget(buttons)

    buttons.add_page("One", "First page.", "")
    buttons.add_page("Two", "Second page.", "")

    assert group_titles(buttons) == []
    assert buttons.count() == 2


def test_a_group_title_is_written_once_for_its_pages(qtbot: QtBot) -> None:
    buttons = PageButtons()
    qtbot.addWidget(buttons)

    buttons.add_page("One", "First.", "Models")
    buttons.add_page("Two", "Second.", "Models")
    buttons.add_page("Three", "Third.", "Archive")

    assert group_titles(buttons) == ["Models", "Archive"]


def test_a_spec_without_a_group_is_still_a_page(make_window: MakeWindow) -> None:
    window = make_window(specs=(PageSpec("x", "X", "Only one.", None),))

    assert window.sidebar.count() == 1
    assert group_titles(window.sidebar) == []
