"""The tidied Library page (M5r3a): five columns, the epoch chosen in a drop-down above the tabs,
Keep only this epoch stressed beside Move to the trash, the actions in one row, the tabs from
Your data on with an Epochs tab, and a right side that never scrolls in a normal window."""

from pathlib import Path

from PySide6.QtWidgets import QWidget
from pytestqt.qtbot import QtBot

from anima_merger.i18n import set_language
from anima_merger.ui.library_page import LibraryPage
from anima_merger.ui.main_window import MainWindow

from .conftest import MakeWindow
from .library_helpers import scanned_window, select

TABS = ["Your data", "General", "Training", "Epochs", "Tags", "Pictures", "Civitai"]


def headers(page: LibraryPage) -> list[str]:
    table = page.table
    found = [table.horizontalHeaderItem(index) for index in range(table.columnCount())]
    return [item.text() for item in found if item is not None]


def tab_titles(page: LibraryPage) -> list[str]:
    tabs = page.detail.tabs
    return [tabs.tabText(index) for index in range(tabs.count())]


def in_view(widget: QWidget) -> bool:
    return widget.isVisible() and not widget.visibleRegion().isEmpty()


def combo_paths(page: LibraryPage) -> list[Path]:
    combo = page.detail.epoch_combo
    return [combo.itemData(index) for index in range(combo.count())]


def ready(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> tuple[MainWindow, LibraryPage]:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    window.resize(1100, 700)
    select(page, "acl")
    qtbot.wait(50)
    return window, page


def test_the_table_has_five_columns(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)

    assert headers(page) == ["Name", "Type", "Generation", "Epochs", "Trigger words"]


def test_the_tabs_start_with_your_data_and_have_the_epochs(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)

    assert tab_titles(page) == TABS
    assert page.detail.tabs.currentIndex() == 0
    assert page.detail.tabs.widget(0) is page.user_box
    assert page.detail.tabs.widget(3) is page.detail.epochs_table


def test_the_tabs_are_in_italian(make_window: MakeWindow) -> None:
    set_language("it")
    window = make_window()
    window.show_page("library")
    page = window.stack.currentWidget()
    assert isinstance(page, LibraryPage)

    assert tab_titles(page) == [
        "I tuoi dati",
        "Generale",
        "Addestramento",
        "Epoche",
        "Tag",
        "Immagini",
        "Civitai",
    ]


def test_the_drop_down_lists_the_epochs_and_shows_the_chosen_one(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    combo = page.detail.epoch_combo

    assert [path.name for path in combo_paths(page)] == [
        "acl-000001.safetensors",
        "acl.safetensors",
    ]
    assert combo.currentData() == page.detail.selected_path()
    assert "acl.safetensors" in combo.currentText()


def test_choosing_in_the_drop_down_selects_the_epoch(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    first = combo_paths(page)[0]

    page.detail.epoch_combo.setCurrentIndex(0)

    assert page.detail.selected_path() == first
    selected = page.detail.epochs_table.selectedItems()
    assert selected and selected[0].text() == first.name


def test_choosing_in_the_epochs_tab_moves_the_drop_down(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)

    page.detail.epochs_table.selectRow(0)

    assert page.detail.epoch_combo.currentIndex() == 0
    assert page.detail.selected_path() == combo_paths(page)[0]


def test_no_training_empties_the_drop_down(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)

    assert page.detail.epoch_combo.count() == 0
    assert not page.detail.epoch_combo.isEnabled()


def test_keep_only_this_epoch_is_stressed_beside_move_to_the_trash(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    keep = page.action_bar.keep_only_button
    trash = page.action_bar.trash_button

    assert keep.property("stressed") is True
    assert "font-weight: bold" in keep.styleSheet()
    assert trash.property("stressed") is not True
    assert keep.parentWidget() is trash.parentWidget()


def test_the_actions_are_in_two_short_rows(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    bar = page.action_bar
    buttons = (bar.analyze_button, bar.preview_button, bar.compat_button, bar.remap_button)

    assert all(bar.send_bar.isAncestorOf(button) for button in buttons)
    assert len({button.geometry().top() for button in buttons}) == 2


def test_the_table_shows_all_its_columns_in_a_normal_window(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)

    assert page.table.horizontalScrollBar().maximum() == 0


def test_the_tabs_fit_without_scroll_arrows_in_a_normal_window(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    bar = page.detail.tabs.tabBar()

    assert bar.width() >= bar.sizeHint().width()


def test_everything_on_the_right_is_in_view_without_scrolling(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    bar = page.action_bar

    for widget in (
        page.detail.title_label,
        page.detail.epoch_combo,
        page.detail.choose_button,
        bar.keep_only_button,
        bar.trash_button,
        bar.analyze_button,
        bar.remap_button,
        page.user_box.save_button,
        page.user_box.note_edit,
    ):
        assert in_view(widget), widget
    assert page.detail_scroll.verticalScrollBar().maximum() == 0


def test_the_folder_of_a_training_is_in_its_title(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)

    assert "acl" in page.detail.title_label.text()
    assert str(tmp_path) in page.detail.title_label.toolTip()


def test_the_drop_down_asks_before_it_drops_changes_of_one_file(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    page.user_box.only_file_check.setChecked(True)
    page.user_box.note_edit.setPlainText("this epoch")
    page.detail.tabs.setCurrentIndex(2)
    asked: list[str] = []

    def keep(text: str) -> bool:
        asked.append(text)
        return False

    page.confirm = keep
    shown = page.detail.selected_path()

    page.detail.epoch_combo.setCurrentIndex(0)

    assert asked and "not saved" in asked[0]
    assert page.detail.selected_path() == shown
    assert page.detail.epoch_combo.currentData() == shown
    assert page.user_box.note_edit.toPlainText() == "this epoch"
    assert page.detail.tabs.currentIndex() == 0  # Your data: the kept changes are shown


def test_the_drop_down_moves_when_the_changes_are_dropped(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)
    page.user_box.only_file_check.setChecked(True)
    page.user_box.note_edit.setPlainText("this epoch")
    page.confirm = lambda text: True
    first = combo_paths(page)[0]

    page.detail.epoch_combo.setCurrentIndex(0)

    assert page.detail.selected_path() == first
    assert page.user_box.note_edit.toPlainText() == ""


def test_no_epoch_selected_empties_the_drop_down_choice(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)

    page.detail.epochs_table.clearSelection()

    assert page.detail.epoch_combo.currentIndex() == -1
    assert page.detail.selected_path() is None


def test_a_small_window_still_reaches_your_data(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page = ready(make_window, qtbot, settings_path, tmp_path)

    window.resize(800, 500)
    qtbot.wait(50)

    assert window.height() <= 520
    page.detail_scroll.ensureWidgetVisible(page.user_box.save_button)
    assert not page.user_box.save_button.visibleRegion().isEmpty()
    assert page.detail_scroll.horizontalScrollBar().maximum() == 0


def test_a_long_folder_does_not_widen_the_detail(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page = ready(make_window, qtbot, settings_path, tmp_path)

    assert page.detail.title_label.minimumSizeHint().width() <= 200


def test_a_long_title_shows_all_its_lines(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page = ready(make_window, qtbot, settings_path, tmp_path)
    title = page.detail.title_label
    title.setText("Training acl in " + "/a-long-folder" * 40)

    window.resize(900, 700)
    qtbot.waitUntil(lambda: title.height() >= title.heightForWidth(title.width()))

    assert title.sizePolicy().hasHeightForWidth()


def test_the_library_does_not_make_the_window_wider_than_700(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, _ = ready(make_window, qtbot, settings_path, tmp_path)

    assert window.minimumSizeHint().width() <= 700
