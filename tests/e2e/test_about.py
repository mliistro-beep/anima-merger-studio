"""The notice "Before you start" at the first start and the Information window (M5r8b)."""

from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

import anima_merger
from anima_merger.about.notice import NOTICE_VERSION, accept_notice
from anima_merger.runtime.settings import load_settings
from anima_merger.ui.about_dialog import AboutDialog
from anima_merger.ui.notice_dialog import NoticeDialog, ensure_notice
from tests.e2e.conftest import MakeWindow

pytestmark = pytest.mark.e2e


def _run_with(click: str, shown: list[str]):  # type: ignore[no-untyped-def]
    def run(dialog: NoticeDialog) -> int:
        shown.append(dialog.text_view.toPlainText())
        getattr(dialog, click).click()
        return dialog.result()

    return run


def test_accept_saves_the_version_and_opens_the_app(qtbot: QtBot, settings_path: Path) -> None:
    shown: list[str] = []

    assert ensure_notice(settings_path, run=_run_with("accept_button", shown))

    assert len(shown) == 1 and "Before you start" in shown[0]
    assert load_settings(settings_path).accepted_notice == NOTICE_VERSION


def test_exit_writes_nothing_and_closes(qtbot: QtBot, settings_path: Path) -> None:
    assert not ensure_notice(settings_path, run=_run_with("exit_button", []))
    assert not settings_path.exists()


def test_once_accepted_the_notice_is_not_shown_again(qtbot: QtBot, settings_path: Path) -> None:
    accept_notice(settings_path)
    shown: list[str] = []

    assert ensure_notice(settings_path, run=_run_with("accept_button", shown))
    assert shown == []


def test_a_settings_file_that_cannot_be_saved_says_why_and_stays(
    qtbot: QtBot, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text("{damaged", encoding="utf-8")
    dialog = NoticeDialog(settings_path)
    qtbot.addWidget(dialog)

    dialog.accept_button.click()

    assert dialog.result() == 0 and not dialog.error_label.isHidden()
    assert "not valid" in dialog.error_label.text() and "Fix or remove" in dialog.error_label.text()
    assert settings_path.read_text(encoding="utf-8") == "{damaged"


def test_the_information_button_opens_version_license_and_credits(
    make_window: MakeWindow,
) -> None:
    window = make_window()

    window.about_button.click()

    dialog = window.about_dialog
    assert isinstance(dialog, AboutDialog) and dialog.isVisible()
    assert dialog.tabs.count() == 3
    info = dialog.info_view.toPlainText()
    assert anima_merger.__version__ in info and "Mauro Liistro" in info
    assert "Before you start" in info
    assert "TERMS AND CONDITIONS" in dialog.license_view.toPlainText()
    assert "ComfyUI" in dialog.credits_view.toPlainText()
    window.about_button.click()
    assert window.about_dialog is dialog  # made once, shown again


def test_exit_on_the_notice_opens_no_window(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, settings_path: Path
) -> None:
    import argparse

    from PySide6.QtWidgets import QApplication

    from anima_merger import main as gui_main
    from anima_merger.ui.main_window import MainWindow

    monkeypatch.setattr(QApplication, "exec", lambda *_args: 7)
    monkeypatch.setattr(gui_main, "ensure_notice", lambda path: False)  # Exit pressed
    before = set(QApplication.topLevelWidgets())

    assert gui_main.run_gui(argparse.Namespace(command="gui")) == 0

    opened = [w for w in QApplication.topLevelWidgets() if w not in before]
    assert not [w for w in opened if isinstance(w, MainWindow)]
    assert not settings_path.exists()


def test_a_settings_file_of_a_newer_app_is_never_to_remove(
    qtbot: QtBot, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text('{"version": 999}', encoding="utf-8")
    dialog = NoticeDialog(settings_path)
    qtbot.addWidget(dialog)

    dialog.accept_button.click()

    text = dialog.error_label.text()
    assert "newer version" in text and "do not remove" in text
    assert settings_path.read_text(encoding="utf-8") == '{"version": 999}'


def test_ctrl_c_in_the_terminal_answers_exit(qtbot: QtBot, settings_path: Path) -> None:
    import signal

    from PySide6.QtCore import QTimer

    from anima_merger.ui.notice_dialog import run_notice

    QTimer.singleShot(50, lambda: signal.raise_signal(signal.SIGINT))

    assert not ensure_notice(settings_path, run=run_notice)
    assert not settings_path.exists()


def test_the_gui_shows_the_notice_first_and_opens_after_accept(
    qtbot: QtBot, monkeypatch: pytest.MonkeyPatch, settings_path: Path
) -> None:
    import argparse

    from PySide6.QtWidgets import QApplication

    from anima_merger import main as gui_main
    from anima_merger.ui.main_window import MainWindow

    def accept(dialog: NoticeDialog) -> int:
        dialog.accept_button.click()
        return dialog.result()

    monkeypatch.setattr(QApplication, "exec", lambda *_args: 0)
    monkeypatch.setattr(gui_main, "ensure_notice", lambda path: ensure_notice(path, run=accept))
    before = set(QApplication.topLevelWidgets())

    assert gui_main.run_gui(argparse.Namespace(command="gui")) == 0

    opened = [w for w in QApplication.topLevelWidgets() if w not in before]
    windows = [w for w in opened if isinstance(w, MainWindow)]
    assert len(windows) == 1 and load_settings(settings_path).accepted_notice == NOTICE_VERSION
    windows[0].close()
