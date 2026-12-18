import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from anima_merger.bootstrap import launch as launch_module
from anima_merger.i18n import set_language

REAL_MODELS_ENV = "ANIMA_MERGER_TEST_MODELS"
DATA_DIR_ENV = "ANIMA_MERGER_DATA_DIR"


@pytest.fixture
def real_models_dirs() -> tuple[Path, ...]:
    """Folders with real Anima files, from ANIMA_MERGER_TEST_MODELS (os.pathsep-separated).

    Integration tests that read real checkpoints or LoRAs use this fixture; without the
    variable they are skipped, so the suite also passes on a machine without models.
    """
    raw = os.environ.get(REAL_MODELS_ENV, "")
    dirs = tuple(Path(p).expanduser().resolve() for p in raw.split(os.pathsep) if p)
    if not dirs:
        pytest.skip(f"{REAL_MODELS_ENV} is not set")
    missing = [str(d) for d in dirs if not d.is_dir()]
    if missing:
        pytest.fail(f"{REAL_MODELS_ENV} names folders that do not exist: {', '.join(missing)}")
    return dirs


@pytest.fixture(autouse=True)
def restore_language() -> Iterator[None]:
    """The interface language is process-wide state: every test starts and ends in English."""
    set_language("en")
    yield
    set_language("en")


@pytest.fixture(autouse=True)
def scratch_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Every run of an operation command writes a History entry in the data folder: by default
    it goes to a scratch folder, never to the user's own. A test that sets or removes the
    variable itself still decides.

    No monkeypatch here: an autouse fixture asking for it would set it up before the test's
    tmp_path, so tmp_path would be removed while a test's patch of os.open is still active."""
    saved = os.environ.get(DATA_DIR_ENV)
    os.environ[DATA_DIR_ENV] = str(tmp_path_factory.getbasetemp() / "data-dir")
    yield
    if saved is None:
        os.environ.pop(DATA_DIR_ENV, None)
    else:
        os.environ[DATA_DIR_ENV] = saved


@pytest.fixture(autouse=True)
def no_desktop_notices() -> Iterator[None]:
    """The launcher tells the desktop when it runs without a terminal, as under pytest: the
    tests never show a notice on the real desktop (a test passes its own `notify`)."""
    saved = launch_module.default_notice
    launch_module.default_notice = lambda text: None
    yield
    launch_module.default_notice = saved
