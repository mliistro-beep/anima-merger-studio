"""core.hashing: the streamed SHA-256 shared by the block map and the merge recipes."""

import hashlib
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.jobs import Cancelled
from tests.unit.test_import_rules import loaded_after


def test_importing_the_hashing_does_not_load_the_blockmap_or_torch() -> None:
    loaded = loaded_after("import anima_merger.core.hashing")
    assert "anima_merger.core.blockmap" not in loaded
    assert "torch" not in loaded


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    from anima_merger.core.hashing import sha256_of_file

    path = tmp_path / "f.bin"
    path.write_bytes(b"anima" * 10)
    assert sha256_of_file(path) == hashlib.sha256(b"anima" * 10).hexdigest()


def test_a_missing_file_is_a_hash_error_that_says_what_to_do(tmp_path: Path) -> None:
    from anima_merger.core.hashing import HashError, sha256_of_file

    with pytest.raises(HashError, match="Check that the file"):
        sha256_of_file(tmp_path / "gone.bin")


def _run_with_timeout(call: Callable[[], object], seconds: float = 5.0) -> BaseException | str:
    """Run `call` on a daemon thread; the exception it raised, "returned", or "hung"."""
    outcome: list[BaseException | str] = []

    def target() -> None:
        try:
            call()
        except BaseException as error:  # noqa: BLE001 - the test reports whatever came out
            outcome.append(error)
        else:
            outcome.append("returned")

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(seconds)
    return outcome[0] if outcome else "hung"


def test_a_fifo_is_refused_at_once_and_does_not_hang(tmp_path: Path) -> None:
    from anima_merger.core.hashing import HashError, sha256_of_file

    fifo = tmp_path / "swapped.safetensors"
    os.mkfifo(fifo)
    try:
        outcome = _run_with_timeout(lambda: sha256_of_file(fifo))
    finally:  # free a thread that is blocked opening the FIFO, if the code under test hangs
        release = os.open(fifo, os.O_RDWR | os.O_NONBLOCK)
        os.close(release)
    assert isinstance(outcome, HashError), outcome
    assert "regular file" in str(outcome)


def test_a_directory_is_a_hash_error(tmp_path: Path) -> None:
    from anima_merger.core.hashing import HashError, sha256_of_file

    with pytest.raises(HashError, match="Check that the file"):
        sha256_of_file(tmp_path)


def test_a_size_that_is_not_the_expected_one_is_file_changed(tmp_path: Path) -> None:
    from anima_merger.core.hashing import sha256_of_file
    from anima_merger.core.io_tensor import FileChanged

    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 100)
    assert sha256_of_file(path, expected_size=100) == hashlib.sha256(b"x" * 100).hexdigest()
    for wrong in (99, 101, 0):
        with pytest.raises(FileChanged):
            sha256_of_file(path, expected_size=wrong)


def test_progress_is_reported_per_chunk_in_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core import hashing
    from anima_merger.core.hashing import sha256_of_file

    monkeypatch.setattr(hashing, "CHUNK_BYTES", 16)
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 100)
    seen: list[tuple[int, int]] = []
    sha256_of_file(path, progress=lambda done, total: seen.append((done, total)))
    assert [d for d, _ in seen] == [16, 32, 48, 64, 80, 96, 100]
    assert {t for _, t in seen} == {100}


def test_cancel_is_asked_between_chunks_of_one_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core import hashing
    from anima_merger.core.hashing import sha256_of_file

    monkeypatch.setattr(hashing, "CHUNK_BYTES", 8)
    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 100)
    polls: list[int] = []

    def cancel() -> bool:
        polls.append(1)
        return len(polls) == 3

    with pytest.raises(Cancelled):
        sha256_of_file(path, cancel=cancel)
    assert len(polls) == 3


def test_hash_files_reports_bytes_over_all_the_files_and_never_goes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core import hashing
    from anima_merger.core.hashing import hash_files

    monkeypatch.setattr(hashing, "CHUNK_BYTES", 16)
    one, two = tmp_path / "1.bin", tmp_path / "2.bin"
    one.write_bytes(b"a" * 40)
    two.write_bytes(b"b" * 20)
    seen: list[tuple[int, int]] = []
    hashes = hash_files(
        [one, two],
        byte_progress=lambda done, total: seen.append((done, total)),
        expected_sizes={one: 40, two: 20},
    )
    assert [d for d, _ in seen] == [16, 32, 40, 56, 60]
    assert {t for _, t in seen} == {60}
    assert hashes[one] == hashlib.sha256(b"a" * 40).hexdigest()


def test_hash_files_checks_the_expected_size_of_each_file(tmp_path: Path) -> None:
    from anima_merger.core.hashing import hash_files
    from anima_merger.core.io_tensor import FileChanged

    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 10)
    with pytest.raises(FileChanged):
        hash_files([path], expected_sizes={path: 11})


class _BrokenHandle:
    """A handle whose reads fail, or end at once, as a file does that is cut or unplugged."""

    def __init__(self, real: Any, fail: bool) -> None:
        self._real, self._fail = real, fail

    def read(self, size: int = -1) -> bytes:
        if self._fail:
            raise OSError(5, "Input/output error")
        return b""

    def __enter__(self) -> "_BrokenHandle":
        return self

    def __exit__(self, *args: object) -> None:
        self._real.close()


@pytest.mark.parametrize("fail", [True, False])
def test_a_read_error_is_a_hash_error_and_a_file_that_ends_early_is_file_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail: bool
) -> None:
    from anima_merger.core import hashing
    from anima_merger.core.hashing import HashError, sha256_of_file
    from anima_merger.core.io import open_regular
    from anima_merger.core.io_tensor import FileChanged

    path = tmp_path / "f.bin"
    path.write_bytes(b"x" * 10)
    real = open_regular

    def broken(target: Path) -> tuple[Any, int]:
        handle, size = real(target)
        return _BrokenHandle(handle, fail), size

    monkeypatch.setattr(hashing, "open_regular", broken)
    with pytest.raises(HashError if fail else FileChanged):
        sha256_of_file(path, expected_size=10)
