"""Where the folder of a grid goes: the one given, or a new one named by model and time."""

from datetime import datetime
from pathlib import Path

import pytest

from anima_merger.cli_generate_output import resolve_grid_folder
from anima_merger.core.errors import AnimaMergerError
from anima_merger.preview.output_name import MAX_SAME_NAME, ImageNameError
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import Settings

NOW = datetime(2026, 11, 15, 10, 30, 5)


def settings(images: Path | None = None) -> Settings:
    return Settings(images_dir=images) if images is not None else Settings()


def resolve(tmp_path: Path, out: Path | None, images: Path | None = None) -> Path:
    paths = RuntimePaths(tmp_path / "data", "linux")
    return resolve_grid_folder(out, settings(images), paths, "My Model", lambda: NOW)


def test_the_default_is_a_new_folder_named_by_model_and_time_in_the_generated_folder(
    tmp_path: Path,
) -> None:
    folder = resolve(tmp_path, None)

    assert folder == tmp_path / "data" / "generated" / "grid_My_Model_20261115-103005"


def test_the_folder_of_the_images_of_the_settings_is_used_when_there_is_one(
    tmp_path: Path,
) -> None:
    images = tmp_path / "pictures"
    images.mkdir()

    assert resolve(tmp_path, None, images).parent == images


def test_a_name_that_is_taken_gets_a_number(tmp_path: Path) -> None:
    images = tmp_path / "pictures"
    (images / "grid_My_Model_20261115-103005").mkdir(parents=True)

    assert resolve(tmp_path, None, images).name == "grid_My_Model_20261115-103005-2"


def test_the_images_folder_that_is_a_file_is_refused(tmp_path: Path) -> None:
    images = tmp_path / "pictures"
    images.write_bytes(b"x")

    with pytest.raises(AnimaMergerError, match="not a folder"):
        resolve(tmp_path, None, images)


def test_a_given_folder_is_made_absolute_and_may_be_new_when_its_parent_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert resolve(tmp_path, Path("grid")) == tmp_path / "grid"


def test_a_given_folder_whose_parent_is_missing_is_refused(tmp_path: Path) -> None:
    with pytest.raises(AnimaMergerError, match="does not exist"):
        resolve(tmp_path, tmp_path / "missing" / "grid")


def test_an_existing_given_folder_must_be_writable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "grid").mkdir()
    monkeypatch.setattr("os.access", lambda *_args: False)

    with pytest.raises(AnimaMergerError, match="not writable"):
        resolve(tmp_path, tmp_path / "grid")


def test_every_numbered_name_taken_is_refused(tmp_path: Path) -> None:
    images = tmp_path / "pictures"
    name = "grid_My_Model_20261115-103005"
    for candidate in (name, *(f"{name}-{n}" for n in range(2, MAX_SAME_NAME + 1))):
        (images / candidate).mkdir(parents=True)

    with pytest.raises(ImageNameError, match=str(MAX_SAME_NAME)):
        resolve(tmp_path, None, images)
