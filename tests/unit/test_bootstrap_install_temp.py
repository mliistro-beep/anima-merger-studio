"""The temporary folder of an installation: in the data folder, not in /tmp, gone at the end."""

import stat
import sys
from pathlib import Path

import pytest

from anima_merger.bootstrap import install_temp
from anima_merger.bootstrap.install_temp import (
    MARKER_NAME,
    TEMP_VARIABLES,
    install_temp_folder,
    temp_environment,
)
from anima_merger.bootstrap.runner import InstallError

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions and links")


def test_every_temporary_variable_points_to_the_folder(tmp_path: Path) -> None:
    # Act
    environment = temp_environment(tmp_path)

    # Assert: TMPDIR on POSIX, TEMP and TMP on Windows
    assert set(TEMP_VARIABLES) == {"TMPDIR", "TEMP", "TMP"}
    assert environment == dict.fromkeys(TEMP_VARIABLES, str(tmp_path))


def test_the_folder_exists_during_the_installation_and_is_removed_after(tmp_path: Path) -> None:
    # Arrange
    folder = tmp_path / "tmp"
    warnings: list[str] = []

    # Act
    with install_temp_folder(folder, warnings.append) as environment:
        (folder / "pip-unpack-1").mkdir()
        (folder / "pip-unpack-1" / "torch.whl").write_bytes(b"x")
        seen = environment["TMPDIR"]
        existed = folder.is_dir()

    # Assert
    assert existed
    assert seen == str(folder)
    assert not folder.exists()
    assert warnings == []


@posix_only
def test_only_the_user_can_use_the_folder(tmp_path: Path) -> None:
    folder = tmp_path / "tmp"
    with install_temp_folder(folder, lambda line: None):
        mode = stat.S_IMODE(folder.stat().st_mode)
    assert mode == 0o700


def test_the_folder_is_removed_when_the_installation_fails(tmp_path: Path) -> None:
    # Arrange
    folder = tmp_path / "tmp"

    # Act / Assert: the error of the installation goes on unchanged
    with (
        pytest.raises(RuntimeError, match="step failed"),
        install_temp_folder(folder, lambda line: None),
    ):
        (folder / "half-written").write_bytes(b"x")
        raise RuntimeError("step failed")
    assert not folder.exists()


def _leftover(folder: Path) -> None:
    """What a run killed before its end leaves: the folder the app made, with pip's files."""
    (folder / "pip-install-old").mkdir(parents=True)
    (folder / "pip-install-old" / "big.whl").write_bytes(b"x" * 10)
    (folder / MARKER_NAME).write_text("")


def test_the_folder_carries_the_mark_of_the_app(tmp_path: Path) -> None:
    folder = tmp_path / "tmp"
    with install_temp_folder(folder, lambda line: None):
        marked = (folder / MARKER_NAME).is_file()
    assert marked


def test_what_an_interrupted_installation_left_is_removed_first(tmp_path: Path) -> None:
    # Arrange: a run killed before it could clean up
    folder = tmp_path / "tmp"
    _leftover(folder)

    # Act
    with install_temp_folder(folder, lambda line: None):
        content = sorted(path.name for path in folder.iterdir())

    # Assert
    assert content == [MARKER_NAME]


@posix_only
def test_a_leftover_with_read_only_files_is_removed_too(tmp_path: Path) -> None:
    # Arrange
    folder = tmp_path / "tmp"
    _leftover(folder)
    (folder / "pip-install-old" / "big.whl").chmod(0o400)
    (folder / "pip-install-old").chmod(0o500)

    # Act
    with install_temp_folder(folder, lambda line: None):
        content = sorted(path.name for path in folder.iterdir())

    # Assert
    assert content == [MARKER_NAME]


def test_a_folder_the_app_did_not_make_is_never_deleted(tmp_path: Path) -> None:
    # Arrange: a data folder chosen by the user, with a tmp folder of the user's own
    folder = tmp_path / "tmp"
    folder.mkdir()
    (folder / "notes.txt").write_text("mine")

    # Act / Assert
    with (
        pytest.raises(InstallError, match="did not make") as caught,
        install_temp_folder(folder, lambda line: None),
    ):
        pytest.fail("the installation must not start")
    assert str(folder) in str(caught.value)
    assert (folder / "notes.txt").read_text() == "mine"


def test_a_file_in_its_place_is_never_deleted(tmp_path: Path) -> None:
    # Arrange
    folder = tmp_path / "tmp"
    folder.write_text("mine")

    # Act / Assert
    with (
        pytest.raises(InstallError, match="did not make"),
        install_temp_folder(folder, lambda line: None),
    ):
        pytest.fail("the installation must not start")
    assert folder.read_text() == "mine"


@posix_only
def test_a_link_left_in_its_place_is_removed_without_touching_its_target(tmp_path: Path) -> None:
    # Arrange
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.txt").write_text("mine")
    folder = tmp_path / "tmp"
    folder.symlink_to(target, target_is_directory=True)

    # Act
    with install_temp_folder(folder, lambda line: None):
        is_link = folder.is_symlink()

    # Assert
    assert not is_link
    assert (target / "keep.txt").read_text() == "mine"


def _refuse(path: Path) -> None:
    raise PermissionError(13, "Permission denied", str(path))


def test_a_leftover_that_cannot_be_removed_stops_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    folder = tmp_path / "tmp"
    _leftover(folder)
    monkeypatch.setattr(install_temp, "remove_path", _refuse)

    # Act / Assert
    with (
        pytest.raises(InstallError, match="delete it by hand") as caught,
        install_temp_folder(folder, lambda line: None),
    ):
        pytest.fail("the installation must not start")
    assert str(folder) in str(caught.value)


def test_a_folder_that_cannot_be_made_stops_before_any_step(tmp_path: Path) -> None:
    # Arrange: a file where the data folder should be
    blocker = tmp_path / "data"
    blocker.write_text("not a folder")

    # Act / Assert
    with (
        pytest.raises(InstallError, match="temporary folder"),
        install_temp_folder(blocker / "tmp", lambda line: None),
    ):
        pytest.fail("the installation must not start")


def test_a_folder_that_cannot_be_removed_at_the_end_is_named_not_hidden(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange: nothing is there at the start, so only the removal at the end is refused
    folder = tmp_path / "tmp"
    warnings: list[str] = []
    monkeypatch.setattr(install_temp, "remove_path", _refuse)

    # Act
    with install_temp_folder(folder, warnings.append):
        pass

    # Assert: the installation itself went well, so only a warning
    assert len(warnings) == 1
    assert str(folder) in warnings[0]
    assert "delete it by hand" in warnings[0]


def test_a_folder_whose_mark_cannot_be_written_is_not_left_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    folder = tmp_path / "tmp"
    real_write = Path.write_bytes

    def refuse_mark(self: Path, data: bytes) -> int:
        if self.name == MARKER_NAME:
            raise OSError(28, "No space left on device")
        return real_write(self, data)

    monkeypatch.setattr(Path, "write_bytes", refuse_mark)

    # Act / Assert
    with (
        pytest.raises(InstallError, match="could not be created"),
        install_temp_folder(folder, lambda line: None),
    ):
        pytest.fail("the installation must not start")
    assert not folder.exists()
