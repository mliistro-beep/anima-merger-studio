"""`grid.lock`: one run at a time in the folder of a grid."""

import json
import os
import stat
from pathlib import Path

import pytest

from anima_merger.preview import grid_lock
from anima_merger.preview.grid_lock import (
    GRID_LOCK,
    GridBusy,
    GridLockError,
    acquire,
    live_owner,
    pid_is_alive,
    release,
)

HOST = "this-host"
MINE = 4242


def put(folder: Path, pid: object = 99, host: str = HOST) -> Path:
    path = folder / GRID_LOCK
    path.write_text(json.dumps({"pid": pid, "host": host}), encoding="utf-8")
    return path


def take(folder: Path, *, alive: bool = True, parents: bool = False) -> grid_lock.GridLock:
    return acquire(
        folder, parents=parents, pid=MINE, pid_alive=lambda pid: alive, host=lambda: HOST
    )


def test_the_lock_is_a_private_file_with_the_pid_and_the_host(tmp_path: Path) -> None:
    lock = take(tmp_path)

    path = tmp_path / GRID_LOCK
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(path.read_text(encoding="utf-8")) == {"pid": MINE, "host": HOST}
    release(lock, pid=MINE, host=lambda: HOST)
    assert not path.exists()


def test_a_missing_folder_is_made_and_removed_again_when_it_is_empty(tmp_path: Path) -> None:
    folder = tmp_path / "a" / "grid"

    lock = take(folder, parents=True)
    release(lock, pid=MINE, host=lambda: HOST)

    assert not folder.exists() and (tmp_path / "a").is_dir()


def test_a_folder_that_got_files_is_kept_at_the_release(tmp_path: Path) -> None:
    folder = tmp_path / "grid"
    lock = take(folder)
    (folder / "grid.json").write_text("{}")

    release(lock, pid=MINE, host=lambda: HOST)

    assert [p.name for p in folder.iterdir()] == ["grid.json"]


def test_a_folder_that_was_there_is_kept_at_the_release(tmp_path: Path) -> None:
    lock = take(tmp_path)
    release(lock, pid=MINE, host=lambda: HOST)
    assert tmp_path.is_dir()


def test_a_folder_that_cannot_be_made_is_a_clear_error(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("x")

    with pytest.raises(GridLockError, match="cannot be made"):
        take(tmp_path / "file" / "grid")


def test_a_lock_of_a_live_run_refuses_and_names_the_pid(tmp_path: Path) -> None:
    put(tmp_path, pid=99)

    with pytest.raises(GridBusy, match=r"another run is working on this folder \(PID 99\)") as e:
        take(tmp_path, alive=True)

    assert "Wait for it" in str(e.value) and "stop it" in str(e.value)
    assert json.loads((tmp_path / GRID_LOCK).read_text())["pid"] == 99


def test_a_lock_of_a_dead_run_is_replaced(tmp_path: Path) -> None:
    put(tmp_path, pid=99)

    take(tmp_path, alive=False)

    assert json.loads((tmp_path / GRID_LOCK).read_text())["pid"] == MINE


def test_a_stale_lock_that_is_taken_while_it_is_replaced_is_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(tmp_path, pid=99)
    real_unlink = os.unlink

    def unlink_then_lose(path: Path) -> None:
        real_unlink(path)
        put(tmp_path, pid=77)

    monkeypatch.setattr(os, "unlink", unlink_then_lose)

    with pytest.raises(GridBusy, match="another run is working on this folder"):
        take(tmp_path, alive=False)


@pytest.mark.parametrize(
    "content",
    [b"", b"not json", b"[1]", b'{"pid": "x", "host": "h"}', b'{"pid": 0, "host": "h"}',
     b'{"pid": true, "host": "h"}', b'{"pid": 5}', b'{"pid": 5, "host": 7}',
     b"x" * 10_000],
)  # fmt: skip
def test_an_unreadable_lock_is_refused_naming_the_file(tmp_path: Path, content: bytes) -> None:
    (tmp_path / GRID_LOCK).write_bytes(content)

    with pytest.raises(GridLockError, match="grid.lock") as error:
        take(tmp_path)

    assert not isinstance(error.value, GridBusy)
    assert "Remove it if no other run is active" in str(error.value)
    assert (tmp_path / GRID_LOCK).read_bytes() == content


def test_a_lock_from_another_host_is_refused(tmp_path: Path) -> None:
    put(tmp_path, host="other")

    with pytest.raises(GridLockError, match="another computer"):
        take(tmp_path, alive=False)

    assert (tmp_path / GRID_LOCK).exists()


def test_a_link_or_a_folder_in_place_of_the_lock_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "target"
    target.write_text("x")
    (tmp_path / GRID_LOCK).symlink_to(target)

    with pytest.raises(GridLockError, match="grid.lock"):
        take(tmp_path)
    assert target.read_text() == "x"

    (tmp_path / GRID_LOCK).unlink()
    (tmp_path / GRID_LOCK).mkdir()
    with pytest.raises(GridLockError, match="grid.lock"):
        take(tmp_path)


def test_a_fifo_is_refused_without_blocking(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / GRID_LOCK)

    with pytest.raises(GridLockError, match="grid.lock"):
        take(tmp_path)


def test_a_lock_that_cannot_be_created_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open

    def refuse(path: Path, flags: int, *args: int) -> int:
        if flags & os.O_CREAT:
            raise PermissionError(13, "Permission denied")
        return real_open(path, flags, *args)

    monkeypatch.setattr(os, "open", refuse)

    with pytest.raises(GridLockError, match="cannot be created"):
        take(tmp_path)


def test_release_removes_only_the_lock_of_this_run(tmp_path: Path) -> None:
    lock = take(tmp_path)
    put(tmp_path, pid=99)  # replaced by another run meanwhile

    release(lock, pid=MINE, host=lambda: HOST)

    assert (tmp_path / GRID_LOCK).exists()


def test_release_never_follows_a_link_or_removes_a_non_file(tmp_path: Path) -> None:
    lock = take(tmp_path)
    (tmp_path / GRID_LOCK).unlink()
    (tmp_path / GRID_LOCK).symlink_to(tmp_path)

    release(lock, pid=MINE, host=lambda: HOST)

    assert (tmp_path / GRID_LOCK).is_symlink()


def test_release_with_the_lock_already_gone_is_quiet(tmp_path: Path) -> None:
    lock = take(tmp_path)
    (tmp_path / GRID_LOCK).unlink()

    release(lock, pid=MINE, host=lambda: HOST)


def test_live_owner_is_none_without_a_lock_or_a_folder(tmp_path: Path) -> None:
    assert live_owner(tmp_path, pid_alive=lambda p: True, host=lambda: HOST) is None
    assert live_owner(tmp_path / "no", pid_alive=lambda p: True, host=lambda: HOST) is None


def test_live_owner_gives_the_pid_of_a_live_run_and_none_for_a_dead_one(tmp_path: Path) -> None:
    put(tmp_path, pid=99)

    assert live_owner(tmp_path, pid_alive=lambda p: True, host=lambda: HOST) == 99
    assert live_owner(tmp_path, pid_alive=lambda p: False, host=lambda: HOST) is None


def test_live_owner_refuses_a_lock_that_cannot_be_used(tmp_path: Path) -> None:
    put(tmp_path, host="other")

    with pytest.raises(GridLockError, match="another computer"):
        live_owner(tmp_path, pid_alive=lambda p: True, host=lambda: HOST)


def test_pid_is_alive_follows_the_signal_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    assert pid_is_alive(os.getpid()) is True

    def gone(pid: int, sig: int) -> None:
        raise ProcessLookupError

    monkeypatch.setattr(os, "kill", gone)
    assert pid_is_alive(1) is False

    def denied(pid: int, sig: int) -> None:
        raise PermissionError

    monkeypatch.setattr(os, "kill", denied)
    assert pid_is_alive(1) is True


def test_the_default_host_is_the_name_of_this_computer() -> None:
    assert grid_lock.this_host() == os.uname().nodename
