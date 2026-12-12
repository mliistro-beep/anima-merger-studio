"""Fixtures of the end-to-end tests: the real window, offscreen, with a fake child for the jobs.

Nothing here touches the real settings or data of the user: every folder the app looks at is
pointed into `tmp_path`, and the window gets its own QSettings file.
"""

import gc
import os
import signal
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"  # before any Qt object exists

from PySide6.QtCore import QSettings  # noqa: E402
from pytestqt.qtbot import QtBot  # noqa: E402

from anima_merger.ui.background_call import wait_for_calls  # noqa: E402
from anima_merger.ui.job_worker import JobWorker, RunFn  # noqa: E402
from anima_merger.ui.main_window import MainWindow  # noqa: E402
from anima_merger.ui.merge_page import MergePage  # noqa: E402
from anima_merger.ui.pages import PAGES, PageSpec  # noqa: E402

from .merge_helpers import FakeMerge, page_of, tiny  # noqa: E402


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    here = Path(__file__).parent
    for item in items:
        if here in Path(str(item.fspath)).parents:
            item.add_marker(pytest.mark.e2e)


@pytest.fixture(autouse=True)
def collect_garbage_in_the_main_thread() -> Iterator[None]:
    """Cyclic garbage that holds Qt objects is freed here, in the main thread, after the test
    has closed its windows. Left alone, Python's collector may run it in a worker thread (a
    header read), and Shiboken then defers the deletion of the Qt objects to the main thread at
    a moment when Qt may already have destroyed them: a random crash."""
    yield
    gc.collect()


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Home, config and data folders inside `tmp_path`; returns the settings file path."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(tmp_path / "datadir"))
    return tmp_path / "config" / "anima-merger-studio" / "settings.json"


@pytest.fixture(autouse=True)
def keep_sigint_handler() -> Iterator[None]:
    """`start_gui` installs a Ctrl+C handler: put the test runner's own back after each test."""
    previous = signal.getsignal(signal.SIGINT)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.fixture
def settings_path(isolated_environment: Path) -> Path:
    return isolated_environment


@pytest.fixture
def store(tmp_path: Path) -> QSettings:
    """A QSettings file of its own, never the one of the user."""
    return QSettings(str(tmp_path / "window.ini"), QSettings.Format.IniFormat)


MakeWindow = Callable[..., MainWindow]


@pytest.fixture
def make_window(qtbot: QtBot, store: QSettings, settings_path: Path) -> Iterator[MakeWindow]:
    """Build windows (closing is not asked about) and stop their jobs when the test ends."""
    made: list[MainWindow] = []

    def make(
        run: RunFn | None = None,
        *,
        window_store: QSettings | None = None,
        confirm_close: Callable[[int], bool] = lambda running: True,
        notify: Callable[[str], None] | None = None,
        confirm_replace: Callable[[str], bool] = lambda text: True,
        specs: tuple[PageSpec, ...] = PAGES,
        locale_name: str = "en_US",
    ) -> MainWindow:
        worker = JobWorker() if run is None else JobWorker(run=run)
        window = MainWindow(
            window_store or store,
            settings_path,
            worker,
            confirm_close=confirm_close,
            notify=notify or (lambda text: None),
            confirm_replace=confirm_replace,
            specs=specs,
            locale_name=lambda: locale_name,
        )
        qtbot.addWidget(window)
        made.append(window)
        return window

    yield make
    for window in made:
        window.worker.shutdown()
    assert wait_for_calls(5000), "a background call of the test is still running"


# -- the Merge page: a window with a fake child, the page, two tiny models and an output -------


@pytest.fixture
def fake() -> FakeMerge:
    return FakeMerge()


@pytest.fixture
def window(make_window: MakeWindow, fake: FakeMerge) -> MainWindow:
    made = make_window(fake)
    made.show()
    return made


@pytest.fixture
def page(window: MainWindow) -> MergePage:
    return page_of(window)


@pytest.fixture
def models(tmp_path: Path) -> tuple[Path, Path, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return (tiny(folder, "a.safetensors", seed=1), tiny(folder, "b.safetensors", seed=2), folder)


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "result.safetensors"
