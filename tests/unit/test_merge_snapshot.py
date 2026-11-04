"""A source that changes during a merge is detected before anything is published."""

import os
from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from anima_merger.core.io_tensor import FileChanged
from tests.unit.conversion_helpers import names_in_dir
from tests.unit.merge_helpers import ckpt, merge


def rewrite_in_place(path: Path) -> None:
    """Change one byte of the data without changing the size; push the time forward so the test
    does not depend on the resolution of the file system clock."""
    before = path.stat()
    with path.open("r+b") as handle:
        handle.seek(before.st_size - 1)
        last = handle.read(1)
        handle.seek(before.st_size - 1)
        handle.write(bytes([last[0] ^ 0xFF]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
    assert path.stat().st_size == before.st_size


@pytest.fixture
def pair(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, f"{n}.safetensors", seed=i + 1) for i, n in enumerate("ab")]


@pytest.mark.parametrize("hash_sources", [True, False])
@pytest.mark.parametrize("which", [0, 1])
def test_a_source_rewritten_during_the_write_is_refused_and_nothing_is_published(
    tmp_path: Path, pair: list[Path], hash_sources: bool, which: int
) -> None:
    header = read_header(pair[0])
    data_bytes = header.file_size - 8 - header.header_size
    triggered: list[int] = []

    def progress(done: int, total: int) -> None:
        if not triggered and done == total:  # the very last tensor has just been written
            triggered.append(done)
            rewrite_in_place(pair[which])

    with pytest.raises(FileChanged, match="changed"):
        merge(tmp_path, pair, hash_sources=hash_sources, progress=progress)
    assert triggered and data_bytes > 0
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_a_source_rewritten_while_it_is_hashed_is_refused(tmp_path: Path, pair: list[Path]) -> None:
    triggered: list[int] = []

    def progress(done: int, total: int) -> None:
        if not triggered:
            triggered.append(done)
            rewrite_in_place(pair[1])

    with pytest.raises(FileChanged):
        merge(tmp_path, pair, progress=progress)
    assert names_in_dir(tmp_path) == ["a.safetensors", "b.safetensors"]


def test_a_source_that_vanishes_is_refused(tmp_path: Path, pair: list[Path]) -> None:
    def progress(done: int, total: int) -> None:
        if done == total and pair[1].exists():
            pair[1].unlink()

    with pytest.raises(FileChanged):
        merge(tmp_path, pair, hash_sources=False, progress=progress)
    assert names_in_dir(tmp_path) == ["a.safetensors"]


def test_unchanged_sources_are_published(tmp_path: Path, pair: list[Path]) -> None:
    _, out = merge(tmp_path, pair, hash_sources=False)
    assert out.exists()
