"""The window: its fourteen pages, switching, and what it remembers between runs."""

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QLabel, QStackedWidget
from pytestqt.qtbot import QtBot

from anima_merger.about.notice import accept_notice
from anima_merger.ui.main_window import MainWindow

from .conftest import MakeWindow

TITLES = [
    "Merge",
    "Bake LoRA",
    "Merge LoRA",
    "Resize LoRA",
    "Extract LoRA",
    "Convert and remap",
    "Analysis",
    "Compatibility",
    "Fix conflict",
    "Preview",
    "LoRA Library",
    "History",
    "Queue",
    "Settings",
]
BUILT = {
    "Merge",
    "Bake LoRA",
    "Merge LoRA",
    "Resize LoRA",
    "Extract LoRA",
    "Analysis",
    "Compatibility",
    "Fix conflict",
    "Preview",
    "Convert and remap",
    "LoRA Library",
    "History",
    "Queue",
    "Settings",
}


def titles(window: MainWindow) -> list[str]:
    return [window.sidebar.button(row).text() for row in range(window.sidebar.count())]


def select(window: MainWindow, title: str) -> None:
    window.sidebar.setCurrentRow(titles(window).index(title))


def test_the_window_has_the_fourteen_pages_in_order(make_window: MakeWindow) -> None:
    window = make_window()
    window.show()

    assert titles(window) == TITLES
    assert isinstance(window.stack, QStackedWidget)
    assert window.stack.count() == 14


def test_the_first_page_is_shown_when_nothing_was_remembered(make_window: MakeWindow) -> None:
    window = make_window()

    assert window.current_page_title() == "Merge"
    assert window.sidebar.currentRow() == 0


@pytest.mark.parametrize("title", [t for t in TITLES if t not in BUILT])
def test_a_page_not_built_yet_says_so_and_what_it_will_do(
    make_window: MakeWindow, title: str
) -> None:
    window = make_window()

    select(window, title)

    page = window.stack.currentWidget()
    assert page is not None
    texts = [label.text() for label in page.findChildren(QLabel)]
    assert title in texts
    assert "Coming in a later version." in texts
    # one more line: what the page will do
    assert len([t for t in texts if t not in (title, "Coming in a later version.")]) == 1


def test_choosing_a_page_in_the_sidebar_shows_it(make_window: MakeWindow) -> None:
    window = make_window()

    select(window, "Queue")
    assert window.stack.currentWidget() is window.queue_page
    select(window, "Settings")
    assert window.stack.currentWidget() is window.settings_page
    select(window, "Merge")
    assert window.stack.currentWidget() is not window.queue_page


def test_show_page_selects_it_by_key(make_window: MakeWindow) -> None:
    window = make_window()

    window.show_page("convert")

    assert window.current_page_title() == "Convert and remap"
    assert window.sidebar.currentRow() == 5


def test_the_last_page_is_remembered(make_window: MakeWindow, store: QSettings) -> None:
    first = make_window()
    select(first, "Convert and remap")
    first.close()

    second = make_window()

    assert second.current_page_title() == "Convert and remap"
    assert second.sidebar.currentRow() == 5


def test_the_size_and_position_are_remembered(make_window: MakeWindow) -> None:
    first = make_window()
    first.show()
    first.resize(700, 500)
    first.move(37, 53)
    first.close()

    second = make_window()
    second.show()

    assert (second.width(), second.height()) == (700, 500)
    assert (second.x(), second.y()) == (37, 53)


@pytest.mark.parametrize("junk", ["no-such-page", "", 7, None, b"\x00"])
def test_a_remembered_page_that_does_not_exist_falls_back_to_the_first(
    make_window: MakeWindow, store: QSettings, junk: object
) -> None:
    store.setValue("window/last_page", junk)

    assert make_window().current_page_title() == "Merge"


def test_damaged_remembered_geometry_does_not_stop_the_window(
    make_window: MakeWindow, store: QSettings, qtbot: QtBot
) -> None:
    store.setValue("window/geometry", b"not a geometry")

    window = make_window()
    window.show()

    assert window.isVisible()


def test_the_remembered_values_live_only_in_the_given_store(
    make_window: MakeWindow, store: QSettings, tmp_path: Path
) -> None:
    window = make_window()
    select(window, "History")
    window.close()
    store.sync()

    assert store.value("window/last_page") == "history"
    assert (tmp_path / "window.ini").is_file()
    assert not (tmp_path / "home" / ".config").exists()


def test_the_organisation_and_application_names_are_set(qtbot: QtBot) -> None:
    from anima_merger.main import create_application

    app = create_application()

    assert app.applicationName() == "anima-merger-studio"
    assert app.organizationName() == "AnimaMergerStudio"
    assert app.style().objectName().lower() == "fusion"
    assert not app.windowIcon().isNull()
    assert app.windowIcon().availableSizes() or app.windowIcon().pixmap(48).width() == 48
    # The window joins the menu entry (Wayland app id, M5f1): the dock shows the same icon.
    assert app.desktopFileName() == "anima-merger-studio"


def test_the_window_icon_is_the_file_of_the_menu_entry() -> None:
    from anima_merger.bootstrap.menu_entry import ENTRY_NAME, ICON_FILE
    from anima_merger.ui.app_icon import ICON_PATH

    assert Path(__file__).parents[2] / ICON_FILE == ICON_PATH
    assert ENTRY_NAME == "anima-merger-studio.desktop"


def test_the_real_window_reads_the_settings_file_of_the_config_folder(
    qtbot: QtBot, store: QSettings, settings_path: Path
) -> None:
    from anima_merger.main import create_window

    settings_path.parent.mkdir(parents=True)
    settings_path.write_text('{"version": 1, "gpu_index": 4}', encoding="utf-8")

    window = create_window(store)
    qtbot.addWidget(window)

    assert window.settings_path == settings_path
    assert window.settings_page.gpu_spin.value() == 4


def test_the_gui_command_opens_the_window_and_returns_the_exit_code_of_the_loop(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings_path: Path
) -> None:
    import argparse

    from PySide6.QtWidgets import QApplication

    from anima_merger.main import run_gui

    monkeypatch.setattr(QApplication, "exec", lambda *_args: 7)
    accept_notice(settings_path)  # the notice was accepted at an earlier start
    before = set(QApplication.topLevelWidgets())

    code = run_gui(argparse.Namespace(command="gui"))

    import gc

    assert gc.isenabled()  # the main-thread GC guard was stopped when the loop ended
    opened = [w for w in QApplication.topLevelWidgets() if w not in before]
    windows = [w for w in opened if isinstance(w, MainWindow)]
    assert code == 7
    assert len(windows) == 1 and windows[0].isVisible()
    windows[0].close()
    assert (tmp_path / "config").is_dir()  # the window kept its place in the temporary config


def test_every_label_of_the_window_is_plain_text(make_window: MakeWindow) -> None:
    from PySide6.QtCore import Qt

    window = make_window()
    labels = window.findChildren(QLabel)

    assert labels
    assert all(label.textFormat() == Qt.TextFormat.PlainText for label in labels)


def test_the_plain_label_helper_shows_markup_as_text() -> None:
    from PySide6.QtCore import Qt

    from anima_merger.ui.widgets.labels import plain_label

    label = plain_label("<b>x</b>", bold=True, wrap=True)

    assert label.textFormat() == Qt.TextFormat.PlainText
    assert label.text() == "<b>x</b>"
    assert label.font().bold()
    assert label.wordWrap()


def test_the_window_keeps_its_state_in_an_ini_file_beside_the_settings_file(
    qtbot: QtBot, settings_path: Path
) -> None:
    from anima_merger.main import create_window

    window = create_window()
    qtbot.addWidget(window)
    window.show_page("history")
    window.close()

    assert (settings_path.parent / "window.ini").is_file()
    assert "history" in (settings_path.parent / "window.ini").read_text(encoding="utf-8")


def test_a_failure_to_open_the_display_is_an_exit_code_with_a_message(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from anima_merger import main as gui_main

    def fail(argv: list[str] | None = None) -> object:
        raise RuntimeError("could not connect to display :99")

    monkeypatch.setattr(gui_main, "create_application", fail)

    assert gui_main.start_gui() == 1

    err = capsys.readouterr().err
    assert "could not open a window" in err
    assert "DISPLAY" in err
    assert "could not connect to display :99" in err
