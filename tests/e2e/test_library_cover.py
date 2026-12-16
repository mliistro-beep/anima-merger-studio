"""The cover of a training on the Library page: shown above the tabs, chosen in the Pictures tab
(M5r4b)."""

from pathlib import Path

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from pytestqt.qtbot import QtBot

from anima_merger.library.index_file import load_index
from anima_merger.ui.library_page import LibraryPage
from tests.unit.picture_helpers import write_png

from .conftest import MakeWindow
from .library_helpers import index_file, scanned_window, select, wait_idle


def pictured(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> tuple[LibraryPage, Path, Path]:
    """A scanned Library whose `acl` has a picture beside its file and a training sample."""
    acl = tmp_path / "loras" / "acl"
    beside = write_png(acl / "acl.preview.png")
    sample = write_png(acl / "sample" / "acl_e000001_00_20261122083834_42.png")
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    window.resize(1100, 700)
    select(page, "acl")
    return page, beside, sample


def test_the_automatic_cover_is_shown_with_where_it_comes_from(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, _, _ = pictured(make_window, qtbot, settings_path, tmp_path)
    detail = page.detail

    qtbot.waitUntil(lambda: not detail.cover_label.pixmap().isNull(), timeout=10_000)
    assert detail.cover_label.text() != "(no preview)"
    assert detail.cover_caption.text() == "Automatic cover: Beside the file. 2 pictures."
    assert detail.cover_label.isVisible()


def test_a_training_without_pictures_hides_the_cover(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)

    select(page, "ink")

    assert not page.detail.cover_label.isVisible()
    assert "No picture for this training" in page.detail.cover_caption.text()


def test_a_click_on_the_cover_opens_the_pictures_tab_at_that_picture(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, beside, _ = pictured(make_window, qtbot, settings_path, tmp_path)
    detail = page.detail

    QTest.mouseClick(detail.cover_label, Qt.MouseButton.LeftButton, pos=QPoint(5, 5))

    assert detail.tabs.currentWidget() is detail.pictures_tab
    assert detail.pictures_tab.selected_picture() == beside


def test_use_as_cover_saves_the_choice_and_shows_it(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, _, sample = pictured(make_window, qtbot, settings_path, tmp_path)
    tab = page.detail.pictures_tab
    tab.all_check.setChecked(True)
    tab.select_picture(sample)
    assert tab.cover_button.isEnabled() and not tab.automatic_button.isEnabled()

    tab.cover_button.click()
    wait_idle(qtbot, page)

    (record,) = load_index(index_file(tmp_path)).runs
    assert record.cover == sample
    assert page.detail.cover_caption.text().startswith("The cover you chose.")
    assert "saved" in page.message_label.text()
    assert page.detail.pictures_tab.automatic_button.isEnabled()
    assert not page.detail.pictures_tab.cover_button.isEnabled()  # it is the cover already


def test_automatic_cover_forgets_the_choice(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, _, sample = pictured(make_window, qtbot, settings_path, tmp_path)
    tab = page.detail.pictures_tab
    tab.all_check.setChecked(True)
    tab.select_picture(sample)
    tab.cover_button.click()
    wait_idle(qtbot, page)

    page.detail.pictures_tab.automatic_button.click()
    wait_idle(qtbot, page)

    assert load_index(index_file(tmp_path)).runs == ()
    assert page.detail.cover_caption.text().startswith("Automatic cover")


def test_no_picture_selected_leaves_use_as_cover_off(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, _, _ = pictured(make_window, qtbot, settings_path, tmp_path)

    assert not page.detail.pictures_tab.cover_button.isEnabled()


def test_the_cover_does_not_make_the_window_wider_than_700(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, _, _ = pictured(make_window, qtbot, settings_path, tmp_path)

    assert page.window().minimumSizeHint().width() <= 700


def _choose_sample(qtbot: QtBot, page: LibraryPage, sample: Path) -> None:
    page.detail.pictures_tab.select_picture(sample)
    page.detail.pictures_tab.cover_button.click()
    wait_idle(qtbot, page)


def test_a_cover_of_another_epoch_shows_every_epoch_when_clicked(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, _, sample = pictured(make_window, qtbot, settings_path, tmp_path)
    _choose_sample(qtbot, page, sample)
    tab = page.detail.pictures_tab
    tab.all_check.setChecked(False)

    QTest.mouseClick(page.detail.cover_label, Qt.MouseButton.LeftButton, pos=QPoint(5, 5))

    assert tab.all_check.isChecked() and tab.selected_picture() == sample


def test_a_chosen_cover_that_is_gone_says_so_and_falls_back(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, beside, sample = pictured(make_window, qtbot, settings_path, tmp_path)
    _choose_sample(qtbot, page, sample)
    sample.unlink()

    page.scan()
    wait_idle(qtbot, page)
    select(page, "acl")

    caption = page.detail.cover_caption.text()
    assert caption.startswith("The picture you chose is gone; automatic cover: Beside the file.")
    assert page.detail.pictures_tab.automatic_button.isEnabled()
    page.detail.pictures_tab.select_picture(beside)  # the automatic one can be chosen
    assert page.detail.pictures_tab.cover_button.isEnabled()


def test_a_save_does_not_load_the_same_cover_again(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page, _, _ = pictured(make_window, qtbot, settings_path, tmp_path)
    label = page.detail.cover_label
    qtbot.waitUntil(lambda: not label.pixmap().isNull(), timeout=10_000)
    before = label.pixmap().cacheKey()

    page.detail.choose_button.setEnabled(True)
    page.choose_epoch(page.detail.selected_path(), True)
    wait_idle(qtbot, page)
    QTest.qWait(50)

    assert label.pixmap().cacheKey() == before


def test_a_cover_load_for_a_training_no_longer_shown_is_dropped(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    acl = tmp_path / "loras" / "acl"
    write_png(acl / "acl.preview.png")
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)

    select(page, "acl")
    select(page, "ink")  # before the event loop makes the thumbnail of acl
    QTest.qWait(50)

    assert page.detail.cover_label.pixmap().isNull()
    assert not page.detail.cover_label.isVisible()
