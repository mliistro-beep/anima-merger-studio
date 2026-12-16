"""Analyze all epochs: the epochs of a training of the Library go to the Compatibility page,
epochs mode, Some files (M5r3b)."""

from pathlib import Path

from pytestqt.qtbot import QtBot

from anima_merger.runtime.settings import Settings, save_settings
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.library_page import LibraryPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.compat_form import CompatMode
from anima_merger.viewmodel.epochs_form import EpochsSource

from .conftest import MakeWindow
from .helpers import wait_until
from .library_helpers import library_page, run_library, select, wait_idle
from .library_helpers import loras as make_loras


def acl_epochs(lib: Path) -> list[str]:
    return [str(lib / "acl" / "acl-000001.safetensors"), str(lib / "acl" / "acl.safetensors")]


def compat_of(window: MainWindow) -> CompatPage:
    page = window._pages["compatibility"]
    assert isinstance(page, CompatPage)
    return page


def scanned(
    make_window: MakeWindow,
    qtbot: QtBot,
    settings_path: Path,
    tmp_path: Path,
    answers: list[str] | None = None,
    answer: bool = True,
) -> tuple[MainWindow, LibraryPage, Path]:
    """A scanned window whose questions are noted in `answers` and answered with `answer`."""
    lib = make_loras(tmp_path)
    save_settings(settings_path, Settings(library_dirs=(lib,)))

    def confirm(text: str) -> bool:
        if answers is not None:
            answers.append(text)
        return answer

    window = make_window(run_library, confirm_replace=confirm)
    window.show()
    page = library_page(window)
    wait_idle(qtbot, page)
    page.scan()
    wait_idle(qtbot, page)
    return window, page, lib


def test_the_button_sits_with_analyze_and_is_on_for_a_training_with_epochs(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    bar = page.action_bar

    assert bar.all_epochs_button.isEnabled()
    assert bar.send_bar.isAncestorOf(bar.all_epochs_button)
    assert bar.all_epochs_button.y() == bar.analyze_button.y()


def test_a_training_with_one_epoch_says_why_the_button_is_off(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned(make_window, qtbot, settings_path, tmp_path)

    select(page, "ink")

    button = page.action_bar.all_epochs_button
    assert not button.isEnabled()
    assert "at least 2" in button.toolTip()


def test_the_epochs_go_to_the_compatibility_page_in_their_order(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, lib = scanned(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")

    page.action_bar.all_epochs_button.click()

    compat = compat_of(window)
    assert window.stack.currentWidget() is compat
    assert compat.mode() is CompatMode.EPOCHS
    form = compat.epochs_fields.current_form()
    assert form.source is EpochsSource.FILES
    assert list(form.files) == acl_epochs(lib)
    assert not compat.is_running()
    # What is seen: the epochs mode, the list of files, the folder hidden; Compare once read.
    fields = compat.epochs_fields
    assert compat.epochs_button.isChecked() and fields.isVisible() and not compat.fields.isVisible()
    assert fields.files_button.isChecked() and fields.file_list.count() == 2
    assert not fields.folder.isVisible()
    wait_until(lambda: not compat.is_checking_form() and not fields.is_reading())
    assert compat.run_button.isEnabled(), compat.run_button.toolTip()


def test_a_folder_chosen_on_the_page_is_kept_in_its_field(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, lib = scanned(make_window, qtbot, settings_path, tmp_path)
    compat = compat_of(window)
    compat.epochs_button.setChecked(True)
    compat.epochs_fields.folder.set_path(str(lib / "ink"))
    select(page, "acl")

    page.action_bar.all_epochs_button.click()

    assert compat.epochs_fields.folder.path() == str(lib / "ink")
    assert compat.epochs_fields.source() is EpochsSource.FILES


def test_other_epochs_on_the_page_are_replaced_after_a_question(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    answers: list[str] = []
    window, page, lib = scanned(make_window, qtbot, settings_path, tmp_path, answers)
    compat_of(window).epochs_fields.set_files(("/elsewhere/a.safetensors",))
    select(page, "acl")

    page.action_bar.all_epochs_button.click()

    assert answers and "Replace them" in answers[0]
    assert list(compat_of(window).epochs_fields.current_form().files) == acl_epochs(lib)


def test_a_refused_question_changes_nothing_and_says_so(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned(make_window, qtbot, settings_path, tmp_path, answer=False)
    compat_of(window).epochs_fields.set_files(("/elsewhere/a.safetensors",))
    select(page, "acl")

    page.action_bar.all_epochs_button.click()

    assert window.stack.currentWidget() is page
    assert compat_of(window).epochs_fields.current_form().files == ("/elsewhere/a.safetensors",)
    assert "Nothing was changed" in page.message_label.text()


def test_a_working_compatibility_page_is_not_changed(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned(make_window, qtbot, settings_path, tmp_path)
    compat = compat_of(window)
    compat.is_running = lambda: True  # type: ignore[method-assign]
    select(page, "acl")

    page.action_bar.all_epochs_button.click()

    assert window.stack.currentWidget() is page
    assert compat.epochs_fields.current_form().files == ()
    assert "working" in page.message_label.text()
