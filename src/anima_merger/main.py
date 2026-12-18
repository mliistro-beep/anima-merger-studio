"""Start of the window: the one place besides `ui/` that imports Qt.

`anima-merger gui` (and `anima-merger` alone, when a display is available) imports this module
only when it runs, so the command line never loads PySide6 otherwise.
"""

import argparse
import os
import sys
from pathlib import Path

from PySide6.QtCore import QLocale, QSettings
from PySide6.QtWidgets import QApplication

from anima_merger.runtime.data_dir import settings_file, window_state_file
from anima_merger.ui.app_icon import app_icon
from anima_merger.ui.gc_guard import install_main_thread_gc
from anima_merger.ui.interrupt import install_interrupt_handler
from anima_merger.ui.job_worker import JobWorker
from anima_merger.ui.language_setup import setup_language
from anima_merger.ui.main_window import APP_NAME, MainWindow
from anima_merger.ui.notice_dialog import ensure_notice

ORGANISATION = "AnimaMergerStudio"
APPLICATION = "anima-merger-studio"
STYLE = "Fusion"


def create_application(argv: list[str] | None = None) -> QApplication:
    """The QApplication (the running one if there is one) with the names, style and icon."""
    existing = QApplication.instance()
    app = existing if isinstance(existing, QApplication) else QApplication(argv or sys.argv[:1])
    app.setOrganizationName(ORGANISATION)
    app.setApplicationName(APPLICATION)
    app.setApplicationDisplayName(APP_NAME)
    app.setStyle(STYLE)
    app.setWindowIcon(app_icon())
    # The menu entry (bootstrap.menu_entry): the dock shows its icon for the window.
    app.setDesktopFileName(APPLICATION)
    return app


def create_window(store: QSettings | None = None, worker: JobWorker | None = None) -> MainWindow:
    """The main window with the real settings file of the user (see `runtime/data_dir.py`).

    What the window remembers goes in `window.ini` beside the settings file, so XDG_CONFIG_HOME
    moves both."""
    path = settings_file(sys.platform, os.environ, Path.home())
    if store is None:
        state = window_state_file(sys.platform, os.environ, Path.home())
        store = QSettings(str(state), QSettings.Format.IniFormat)
    return MainWindow(store, path, worker if worker is not None else JobWorker())


def stop_jobs_on_quit(app: QApplication, worker: JobWorker) -> None:
    """Stop the jobs when the app quits without the window closing (Ctrl+C, a logout, quit()).
    `JobWorker.shutdown` may run twice: after a close it has nothing left to do."""
    app.aboutToQuit.connect(worker.shutdown)


_NO_DISPLAY = (
    "Anima Merger Studio could not open a window ({reason}). Check that a graphical session is "
    "running and that the variable DISPLAY (or WAYLAND_DISPLAY) points to it; over ssh, connect "
    "with 'ssh -X'. Without a window, the same operations work from the terminal: see "
    "'anima-merger --help'."
)


def start_gui() -> int:
    """Open the window and run until it is closed; the exit code of the application.

    A DISPLAY that is set but stale (the X server is gone) makes Qt itself print its error and
    abort the process before Python can see anything: nothing can be caught then, and the
    message of Qt (\"could not connect to display\") is the one the user sees. What Python can
    catch becomes exit code 1 with the advice above.
    """
    try:
        app = create_application()
    except RuntimeError as exc:
        sys.stderr.write(_NO_DISPLAY.format(reason=exc) + "\n")
        return 1
    settings_path = settings_file(sys.platform, os.environ, Path.home())
    setup_language(app, settings_path, QLocale().name())  # before any text of the window exists
    if not ensure_notice(settings_path):
        return 0  # Exit on the notice: nothing was written
    window = create_window()
    stop_jobs_on_quit(app, window.worker)
    interrupt_timer = install_interrupt_handler(app.quit)  # kept alive while the loop runs
    gc_guard = install_main_thread_gc()  # cycles with Qt objects freed on this thread only
    window.show()
    code = app.exec()
    interrupt_timer.stop()
    gc_guard.stop()
    return code


def run_gui(args: argparse.Namespace) -> int:
    """The `gui` command."""
    del args  # the command has no options
    return start_gui()
