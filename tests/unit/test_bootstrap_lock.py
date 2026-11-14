"""One setup at a time in a data folder."""

import fcntl
import os
import stat
from pathlib import Path

import pytest

from anima_merger.bootstrap.lock import LOCK_NAME, SetupAlreadyRunning, install_lock
from anima_merger.bootstrap.runner import InstallError
from anima_merger.runtime.paths import RuntimePaths


def test_the_lock_is_held_inside_the_block_and_free_after(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path)

    with install_lock(paths):
        with pytest.raises(SetupAlreadyRunning) as caught, install_lock(paths):
            pass
        assert "another setup is running" in str(caught.value)
        assert repr(str(tmp_path)) in str(caught.value)

    with install_lock(paths):
        pass
    assert stat.S_IMODE((tmp_path / LOCK_NAME).stat().st_mode) == 0o600


def test_the_lock_is_released_when_the_block_fails(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path)
    with pytest.raises(RuntimeError), install_lock(paths):
        raise RuntimeError("boom")
    with install_lock(paths):
        pass


def test_a_lock_held_by_another_program_is_respected(tmp_path: Path) -> None:
    descriptor = os.open(tmp_path / LOCK_NAME, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(descriptor, fcntl.LOCK_EX)
    try:
        with pytest.raises(SetupAlreadyRunning), install_lock(RuntimePaths(tmp_path)):
            pass
    finally:
        os.close(descriptor)


def test_a_link_in_place_of_the_lock_file_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "victim.txt"
    target.write_text("keep")
    (tmp_path / LOCK_NAME).symlink_to(target)
    with (
        pytest.raises(InstallError, match="could not be opened"),
        install_lock(RuntimePaths(tmp_path)),
    ):
        pass
    assert target.read_text() == "keep"


def test_a_missing_data_folder_is_a_typed_error(tmp_path: Path) -> None:
    with (
        pytest.raises(InstallError, match="could not be opened"),
        install_lock(RuntimePaths(tmp_path / "missing")),
    ):
        pass
