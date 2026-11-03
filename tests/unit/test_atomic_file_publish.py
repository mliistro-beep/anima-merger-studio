"""write_atomic publishing: a swapped partial is refused; only missing hard links fall back."""

import errno
import os
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pytest

from anima_merger.core.atomic_file import SafeWriteError, check_destination, write_atomic


def _put(data: bytes) -> Callable[[BinaryIO], None]:
    def fill(handle: BinaryIO) -> None:
        handle.write(data)

    return fill


def _partial_of(folder: Path) -> Path:
    (partial,) = (p for p in folder.iterdir() if p.name.endswith(".partial"))
    return partial


def _swap_with_symlink(victim: Path) -> Callable[[Path], None]:
    def swap(partial: Path) -> None:
        partial.unlink()
        partial.symlink_to(victim)

    return swap


def _swap_with_file(partial: Path) -> None:
    partial.unlink()
    partial.write_bytes(b"planted by someone else")


def _filling(folder: Path, swap: Callable[[Path], None]) -> Callable[[BinaryIO], None]:
    def fill(handle: BinaryIO) -> None:
        handle.write(b"our data")
        handle.flush()
        swap(_partial_of(folder))

    return fill


@pytest.mark.parametrize("overwrite", [False, True])
@pytest.mark.parametrize("kind", ["symlink", "other file"])
def test_a_partial_swapped_during_the_write_is_never_published(
    tmp_path: Path, overwrite: bool, kind: str
) -> None:
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"do not touch")
    dest = tmp_path / "m.bin"
    if overwrite:
        dest.write_bytes(b"old content")
    swap = _swap_with_symlink(victim) if kind == "symlink" else _swap_with_file

    with pytest.raises(SafeWriteError, match="replaced while it was being written"):
        write_atomic(dest, _filling(tmp_path, swap), overwrite=overwrite)

    assert victim.read_bytes() == b"do not touch"
    if overwrite:
        assert dest.read_bytes() == b"old content"
    else:
        assert not dest.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        ["victim.txt", "m.bin"] if overwrite else ["victim.txt"]
    )


def test_the_hard_link_is_made_without_following_a_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, object]] = []
    real_link = os.link

    def spy(src: Path, dst: Path, **kwargs: object) -> None:
        seen.append(kwargs)
        real_link(src, dst, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "link", spy)
    write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    assert seen == [{"follow_symlinks": False}]


FALLBACK = [
    errno.EPERM,
    errno.ENOTSUP,
    errno.EOPNOTSUPP,
    errno.EXDEV,
    errno.EMLINK,
    errno.ENOSYS,
    errno.EACCES,
]
PLAIN_FAILURE = [errno.ENOSPC, errno.EIO, errno.EROFS, errno.EDQUOT]


def _link_fails(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "link", refuse)


@pytest.mark.parametrize("code", FALLBACK)
def test_a_missing_link_feature_falls_back_to_a_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    _link_fails(monkeypatch, code)
    out = write_atomic(tmp_path / "m.bin", _put(b"new"), overwrite=False)
    assert out.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


@pytest.mark.parametrize("code", PLAIN_FAILURE)
def test_any_other_link_failure_is_a_plain_error_and_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    _link_fails(monkeypatch, code)
    with pytest.raises(SafeWriteError, match=os.strerror(code)):
        write_atomic(tmp_path / "m.bin", _put(b"new"), overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_dot_dot_is_normalised_lexically_not_through_links(tmp_path: Path) -> None:
    real = tmp_path / "real"
    (real / "deep").mkdir(parents=True)
    (tmp_path / "link").symlink_to(real / "deep", target_is_directory=True)
    # Lexically `link/../x` is `tmp_path/x`; through the link it would be `real/x`.
    assert check_destination(
        tmp_path / "link" / ".." / "x.bin", overwrite=False, suffix=".bin"
    ) == (tmp_path / "x.bin")


def test_a_partial_deleted_during_the_write_is_a_plain_error(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError, match="replaced while it was being written"):
        write_atomic(
            tmp_path / "m.bin",
            _filling(tmp_path, lambda partial: partial.unlink()),
            overwrite=False,
        )
    assert list(tmp_path.iterdir()) == []
