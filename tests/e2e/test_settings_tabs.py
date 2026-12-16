"""The Settings page in four tabs (M5r2): General, Preview models, Folders and recent files,
Library and Civitai. Each part is in its tab, Clear the recent files is in view without
scrolling, and the hand-overs from other pages open the right tab."""

from pathlib import Path

from PySide6.QtWidgets import QScrollArea, QWidget
from pytestqt.qtbot import QtBot

from anima_merger.i18n import set_language
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.settings_page import SettingsPage

from .conftest import MakeWindow

TITLES = ["General", "Preview models", "Folders and recent files", "Library and Civitai"]


def tab_titles(page: SettingsPage) -> list[str]:
    return [page.tabs.tabText(index) for index in range(page.tabs.count())]


def tabs_of(page: SettingsPage) -> list[QWidget]:
    found = [page.tabs.widget(index) for index in range(page.tabs.count())]
    return [tab for tab in found if tab is not None]


def tab_of(page: SettingsPage, widget: QWidget) -> int:
    """The index of the tab that holds this widget."""
    for index, tab in enumerate(tabs_of(page)):
        if tab is widget or tab.isAncestorOf(widget):
            return index
    raise AssertionError("not in a tab")


def in_view(widget: QWidget) -> bool:
    return widget.isVisible() and not widget.visibleRegion().isEmpty()


def shown(window: MainWindow, qtbot: QtBot, tab: str) -> SettingsPage:
    window.resize(1100, 700)
    window.show_page("settings")
    page = window.settings_page
    page.show_tab(tab)
    qtbot.wait(50)
    return page


def test_the_page_has_four_tabs_in_order(window: MainWindow) -> None:
    assert tab_titles(window.settings_page) == TITLES


def test_the_tabs_are_in_italian(make_window: MakeWindow) -> None:
    set_language("it")

    window = make_window()

    assert tab_titles(window.settings_page) == [
        "Generale",
        "Modelli delle anteprime",
        "Cartelle e recenti",
        "Libreria e Civitai",
    ]


def test_each_part_is_in_its_tab(window: MainWindow) -> None:
    page = window.settings_page

    assert tab_of(page, page.data_dir_picker) == 0
    assert tab_of(page, page.images_dir_picker) == 0
    assert tab_of(page, page.gpu_spin) == 0
    assert tab_of(page, page.language_combo) == 0
    assert tab_of(page, page.save_button) == 0
    assert tab_of(page, page.reload_button) == 0
    assert tab_of(page, page.models_table) == 1
    assert tab_of(page, page.runtime_button) == 1
    assert tab_of(page, page.output_box) == 2
    assert tab_of(page, page.recent_box) == 2
    assert tab_of(page, page.library_box) == 3
    assert tab_of(page, page.civitai_box) == 3


def test_the_general_tab_is_shown_first(window: MainWindow) -> None:
    assert window.settings_page.tabs.currentIndex() == 0


def test_clear_the_recent_files_is_in_view_without_scrolling(
    window: MainWindow, qtbot: QtBot
) -> None:
    page = shown(window, qtbot, "folders")

    assert in_view(page.recent_box.clear_button)


def test_every_tab_shows_its_first_and_last_part_in_a_normal_window(
    window: MainWindow, qtbot: QtBot
) -> None:
    page = shown(window, qtbot, "general")
    assert in_view(page.data_dir_picker) and in_view(page.save_button)
    page = shown(window, qtbot, "models")
    assert in_view(page.runtime_button) and in_view(page.models_table)
    page = shown(window, qtbot, "folders")
    assert in_view(page.output_box) and in_view(page.recent_box)
    page = shown(window, qtbot, "library")
    assert in_view(page.library_box) and in_view(page.civitai_box)


def test_the_messages_of_the_file_are_seen_from_every_tab(window: MainWindow) -> None:
    page = window.settings_page

    assert len(tabs_of(page)) == 4
    assert not any(tab.isAncestorOf(page.message_label) for tab in tabs_of(page))
    assert not any(tab.isAncestorOf(page.warning_label) for tab in tabs_of(page))


def test_an_unknown_tab_leaves_the_tab_shown(window: MainWindow) -> None:
    page = window.settings_page
    page.show_tab("library")

    page.show_tab("nowhere")

    assert page.tabs.currentIndex() == 3


def test_changing_the_library_folders_opens_the_library_tab(
    window: MainWindow, qtbot: QtBot
) -> None:
    window.show_page("library")

    window.change_library_folders()
    qtbot.wait(50)

    page = window.settings_page
    assert window.stack.currentWidget() is page
    assert page.tabs.currentIndex() == 3
    assert in_view(page.library_box.add_button)


def test_changing_the_images_folder_opens_the_general_tab(window: MainWindow, qtbot: QtBot) -> None:
    window.settings_page.show_tab("library")
    window.show_page("preview")

    window.change_images_folder()
    qtbot.wait(50)

    page = window.settings_page
    assert page.tabs.currentIndex() == 0
    assert in_view(page.images_dir_picker)


def test_a_file_that_cannot_be_used_is_told_on_every_tab(
    make_window: MakeWindow, settings_path: Path, qtbot: QtBot
) -> None:
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text('{"version": 9}', encoding="utf-8")
    window = make_window()
    window.show()

    for key in ("general", "models", "folders", "library"):
        page = shown(window, qtbot, key)
        assert "newer version" in page.message_label.text()
        assert in_view(page.message_label)
    assert not page.library_box.add_button.isEnabled()
    assert not page.save_button.isEnabled()


def test_a_short_window_scrolls_inside_the_tab(window: MainWindow, qtbot: QtBot) -> None:
    window.show_page("settings")
    page = window.settings_page
    page.show_tab("general")
    window.resize(700, 300)
    qtbot.wait(50)

    scroll = page.tabs.currentWidget()

    assert isinstance(scroll, QScrollArea)
    assert scroll.verticalScrollBar().maximum() > 0
