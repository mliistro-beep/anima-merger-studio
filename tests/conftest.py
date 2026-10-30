import os
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
REAL_MODELS_ENV = "ANIMA_MERGER_TEST_MODELS"


@pytest.fixture
def fixtures_dir() -> Path:
    return FIXTURES_DIR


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
