"""The layout of the data folder: venv, sd-scripts, models, markers, images, work files, logs."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from anima_merger.runtime.data_dir import DataDirError
from anima_merger.runtime.paths import RuntimePaths, create_folders

ROOT = Path("/data/anima-merger-studio")


def test_every_part_is_under_the_root() -> None:
    paths = RuntimePaths(ROOT, platform="linux")
    assert paths.venv_dir == ROOT / "venv"
    assert paths.sd_scripts_dir == ROOT / "sd-scripts"
    assert paths.models_dir == ROOT / "models"
    assert paths.markers_dir == ROOT / "markers"
    assert paths.generated_dir == ROOT / "generated"
    assert paths.work_dir == ROOT / "work"
    assert paths.logs_dir == ROOT / "logs"


def test_the_venv_python_depends_on_the_system() -> None:
    assert RuntimePaths(ROOT, platform="linux").venv_python == ROOT / "venv/bin/python"
    assert RuntimePaths(ROOT, platform="darwin").venv_python == ROOT / "venv/bin/python"
    assert RuntimePaths(ROOT, platform="win32").venv_python == ROOT / "venv/Scripts/python.exe"


def test_the_paths_cannot_be_changed() -> None:
    paths = RuntimePaths(ROOT)
    with pytest.raises(FrozenInstanceError):
        paths.root = Path("/elsewhere")  # type: ignore[misc]


def test_a_relative_root_is_refused() -> None:
    with pytest.raises(DataDirError, match="full path"):
        RuntimePaths(Path("relative/data"))


def test_create_folders_makes_the_folders_the_app_writes_into(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path / "data")

    create_folders(paths)

    made = sorted(p.name for p in paths.root.iterdir())
    # The venv and sd-scripts are made by the installer: an empty one would look installed.
    assert made == ["generated", "logs", "markers", "models", "work"]


def test_create_folders_can_run_again_and_keeps_what_is_there(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path)
    create_folders(paths)
    kept = paths.generated_dir / "image.png"
    kept.write_bytes(b"x")

    create_folders(paths)

    assert kept.read_bytes() == b"x"


def test_create_folders_says_what_is_in_the_way(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path)
    paths.logs_dir.write_text("a file where the folder should be")

    with pytest.raises(DataDirError) as caught:
        create_folders(paths)

    text = str(caught.value)
    assert repr(str(paths.logs_dir)) in text
    assert "could not be created" in text
