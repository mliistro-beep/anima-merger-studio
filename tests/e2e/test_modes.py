"""Simple and Advanced mode: the controller, and the switch of the main window."""

import shiboken6
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QLabel, QVBoxLayout, QWidget
from pytestqt.qtbot import QtBot

from anima_merger.i18n import set_language
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.mode_switch import ModeController
from anima_merger.viewmodel.modes import UiMode

from .conftest import MakeWindow


def page(qtbot: QtBot, controller: ModeController) -> tuple[QWidget, QDoubleSpinBox, QLabel]:
    host = QWidget()
    qtbot.addWidget(host)
    spin = QDoubleSpinBox()
    label = QLabel("Low")
    simple = QLabel("Method")
    layout = QVBoxLayout(host)
    for widget in (simple, label, spin):
        layout.addWidget(widget)
    controller.register("merge.method", [simple], advanced=False)
    controller.register("merge.low", [label, spin], advanced=True)
    host.show()
    return host, spin, label


def test_simple_mode_hides_the_advanced_fields(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)

    host, spin, label = page(qtbot, controller)

    assert host.isVisible() and spin.isHidden() and label.isHidden()


def test_advanced_mode_shows_them_and_going_back_hides_them_again(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host, spin, label = page(qtbot, controller)

    controller.set_mode(UiMode.ADVANCED)
    assert spin.isVisible() and label.isVisible()
    controller.set_mode(UiMode.SIMPLE)

    assert spin.isHidden() and label.isHidden()


def test_switching_does_not_lose_values(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.ADVANCED)
    host, spin, _ = page(qtbot, controller)
    spin.setValue(0.37)

    controller.set_mode(UiMode.SIMPLE)
    controller.set_mode(UiMode.ADVANCED)

    assert spin.value() == 0.37
    assert host.isVisible()


def test_a_field_registered_later_follows_the_current_mode(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host = QWidget()
    qtbot.addWidget(host)
    late = QLabel("late", host)
    host.show()

    controller.register("page.late", [late], advanced=True)

    assert late.isHidden()


def test_simple_fields_stay_visible_in_both_modes(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host, _, _ = page(qtbot, controller)
    simple = host.findChildren(QLabel)[0]

    assert simple.isVisible()
    controller.set_mode(UiMode.ADVANCED)
    assert simple.isVisible()


def test_the_signal_fires_only_when_the_mode_changes(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    seen: list[UiMode] = []
    controller.mode_changed.connect(seen.append)

    controller.set_mode(UiMode.SIMPLE)
    controller.set_mode(UiMode.ADVANCED)
    controller.set_mode(UiMode.ADVANCED)

    assert seen == [UiMode.ADVANCED]
    assert controller.mode() is UiMode.ADVANCED


def test_a_destroyed_widget_does_not_break_a_switch(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.ADVANCED)
    host, _, _ = page(qtbot, controller)

    host.deleteLater()
    qtbot.waitUntil(lambda: not _alive(host))
    controller.set_mode(UiMode.SIMPLE)

    assert controller.mode() is UiMode.SIMPLE


def test_a_field_the_page_hid_stays_hidden_in_advanced_mode(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.ADVANCED)
    host, spin, label = page(qtbot, controller)
    label.hide()  # the page decided: not wanted now, whatever the mode

    controller.set_mode(UiMode.SIMPLE)
    controller.set_mode(UiMode.ADVANCED)

    assert label.isHidden() and spin.isVisible()


def test_a_field_hidden_before_it_was_registered_stays_hidden_in_advanced_mode(
    qtbot: QtBot,
) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host = QWidget()
    qtbot.addWidget(host)
    label = QLabel("Low", host)
    label.hide()
    controller.register("page.low", [label], advanced=True)
    host.show()

    controller.set_mode(UiMode.ADVANCED)

    assert label.isHidden()
    controller.set_wanted(label, True)
    assert label.isVisible()


def test_what_the_page_wants_while_the_mode_hides_a_field_is_kept(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host, spin, label = page(qtbot, controller)

    controller.set_wanted(label, False)  # a plain hide() cannot be seen on a hidden widget
    controller.set_mode(UiMode.ADVANCED)
    assert label.isHidden() and spin.isVisible()
    controller.set_wanted(label, True)
    assert label.isVisible()
    controller.set_mode(UiMode.SIMPLE)
    assert label.isHidden()
    controller.set_mode(UiMode.ADVANCED)
    assert label.isVisible()


def test_set_wanted_on_a_widget_nobody_registered_just_shows_or_hides_it(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host, _, _ = page(qtbot, controller)
    other = QLabel("other", host)

    controller.set_wanted(other, False)
    assert other.isHidden()
    controller.set_wanted(other, True)
    assert other.isVisible()


def test_a_field_the_page_shows_again_in_simple_mode_stays_hidden_until_advanced(
    qtbot: QtBot,
) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host, spin, label = page(qtbot, controller)

    spin.setVisible(True)  # the page refreshes its widgets while the mode forbids this one

    assert spin.isHidden()
    controller.set_mode(UiMode.ADVANCED)
    assert spin.isVisible()


def test_a_field_the_page_does_not_want_is_not_shown_by_advanced(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host, spin, label = page(qtbot, controller)

    controller.set_wanted(spin, False)
    controller.set_mode(UiMode.ADVANCED)

    assert spin.isHidden()


def test_registering_a_widget_without_a_parent_shows_no_window(qtbot: QtBot) -> None:
    for mode in (UiMode.SIMPLE, UiMode.ADVANCED):
        controller = ModeController(mode)
        loose = QLabel("loose")
        qtbot.addWidget(loose)
        before = {w for w in QApplication.topLevelWidgets() if w.isVisible()}

        controller.register("page.loose", [loose], advanced=True)
        controller.set_mode(UiMode.ADVANCED if mode is UiMode.SIMPLE else UiMode.SIMPLE)
        controller.set_mode(mode)

        assert not loose.isVisible()
        assert {w for w in QApplication.topLevelWidgets() if w.isVisible()} == before


def test_a_loose_advanced_widget_follows_the_mode_once_it_has_a_parent(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host = QWidget()
    qtbot.addWidget(host)
    loose = QLabel("loose")
    controller.register("page.loose", [loose], advanced=True)
    loose.setParent(host)
    host.show()

    assert loose.isHidden()
    controller.set_mode(UiMode.ADVANCED)
    assert loose.isVisible()


def test_destroyed_widgets_are_dropped_from_the_registry(qtbot: QtBot) -> None:
    controller = ModeController(UiMode.SIMPLE)
    host, spin, label = page(qtbot, controller)
    count = controller.widget_count()

    shiboken6.delete(spin)

    assert controller.widget_count() == count - 1


def _alive(widget: QWidget) -> bool:
    import shiboken6

    return shiboken6.isValid(widget)


def test_the_window_starts_in_simple_mode_with_a_switch(make_window: MakeWindow) -> None:
    window = make_window()

    assert window.modes.mode() is UiMode.SIMPLE
    assert not window.advanced_check.isChecked()
    assert "advanced" in window.advanced_check.toolTip().lower()


def test_the_switch_changes_the_mode_of_the_pages(make_window: MakeWindow) -> None:
    window = make_window()

    window.advanced_check.setChecked(True)
    assert window.modes.mode() is UiMode.ADVANCED
    window.advanced_check.setChecked(False)

    assert window.modes.mode() is UiMode.SIMPLE


def test_the_mode_is_remembered_in_the_window_state(
    make_window: MakeWindow, store: QSettings
) -> None:
    window = make_window()
    window.advanced_check.setChecked(True)
    window.close()

    again = make_window()

    assert again.modes.mode() is UiMode.ADVANCED
    assert again.advanced_check.isChecked()


def test_a_damaged_saved_mode_means_simple(make_window: MakeWindow, store: QSettings) -> None:
    store.setValue("window/mode", "banana")

    window: MainWindow = make_window()

    assert window.modes.mode() is UiMode.SIMPLE


def test_pages_get_the_controller_and_the_language_from_the_window(
    make_window: MakeWindow,
) -> None:
    from anima_merger.ui.pages import PageContext, PageSpec

    seen: list[PageContext] = []

    def build(context: PageContext) -> QWidget:
        seen.append(context)
        return QWidget()

    set_language("it")  # the app sets it once at start; the cards follow the window's language

    window = make_window(specs=(PageSpec("x", "X", "One.", build),), locale_name="en_US")

    assert seen[0].modes is window.modes
    assert seen[0].language() == "it"
