import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from anima_merger.i18n import set_language

REAL_MODELS_ENV = "ANIMA_MERGER_TEST_MODELS"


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
