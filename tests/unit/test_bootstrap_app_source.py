"""Where the app to install comes from: the folder `launcher.py` gives, else the running code's."""

from pathlib import Path

import pytest

from anima_merger.bootstrap import plan
from anima_merger.bootstrap.plan import running_app_source
from anima_merger.runtime.data_dir import APP_HOME_ENV, DataDirError


def test_without_the_launcher_the_source_is_the_folder_of_the_running_code() -> None:
    # Arrange
    expected = Path(plan.__file__).resolve().parents[3]

    # Act
    source = running_app_source({})

    # Assert
    assert source == expected
    assert (source / "pyproject.toml").is_file()


def test_the_folder_given_by_the_launcher_wins_over_the_running_code(tmp_path: Path) -> None:
    # Arrange: the app runs from the venv, where no pyproject.toml exists
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'anima-merger'\n")

    # Act
    source = running_app_source({APP_HOME_ENV: str(tmp_path)})

    # Assert
    assert source == tmp_path


def test_the_launcher_folder_is_kept_even_without_pyproject_so_the_plan_names_it(
    tmp_path: Path,
) -> None:
    # Act
    source = running_app_source({APP_HOME_ENV: str(tmp_path / "app")})

    # Assert: the install plan then reports the missing pyproject.toml in that folder
    assert source == tmp_path / "app"


def test_a_launcher_folder_that_is_not_a_full_path_is_refused() -> None:
    # Act / Assert
    with pytest.raises(DataDirError):
        running_app_source({APP_HOME_ENV: "relative/folder"})


def test_an_empty_launcher_folder_counts_as_no_launcher() -> None:
    # Act
    source = running_app_source({APP_HOME_ENV: ""})

    # Assert
    assert source == Path(plan.__file__).resolve().parents[3]
