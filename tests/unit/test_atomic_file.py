"""write_atomic and leftover_partials: binary safe writing, visible partial name, folder sync."""

import errno
import io
import os
import re
import stat
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import pytest

from anima_merger.core import atomic_file
from anima_merger.core.atomic_file import (
    SafeWriteError,
    check_destination,
    leftover_partials,
    write_atomic,
)
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.jobs import Cancelled

PARTIAL_RE = r"^{name}\.[0-9a-f]{{16}}\.partial$"
PAYLOAD = bytes(range(256)) * 40 + b"\r\n\x00\n"


def _put(data: bytes) -> Callable[[BinaryIO], None]:
    def fill(handle: BinaryIO) -> None:
        handle.write(data)

    return fill


def test_binary_content_is_kept_byte_for_byte(tmp_path: Path) -> None:
    out = write_atomic(tmp_path / "m.safetensors", _put(PAYLOAD), overwrite=False)
    assert out == tmp_path / "m.safetensors"
    assert out.read_bytes() == PAYLOAD


def test_the_error_type_belongs_to_the_application_family() -> None:
    assert issubclass(SafeWriteError, AnimaMergerError)


def test_the_partial_is_visible_and_randomly_named_while_filling(tmp_path: Path) -> None:
    seen: list[list[str]] = []

    def fill(handle: BinaryIO) -> None:
        handle.write(b"x")
        seen.append([n for n in os.listdir(tmp_path) if n.endswith(".partial")])

    write_atomic(tmp_path / "model.safetensors", fill, overwrite=False)
    write_atomic(tmp_path / "model.safetensors", fill, overwrite=True)
    (first,), (second,) = seen
    pattern = PARTIAL_RE.format(name=re.escape("model.safetensors"))
    assert re.match(pattern, first) and re.match(pattern, second)
    assert not first.startswith(".")
    assert first != second


def test_nothing_is_left_after_success(tmp_path: Path) -> None:
    write_atomic(tmp_path / "m.bin", _put(b"abc"), overwrite=False)
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


def _disk_full(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(_self: object, _data: object) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(atomic_file._RawFile, "write", refuse)


@pytest.mark.parametrize("big_write", [True, False])
def test_a_disk_failure_inside_fill_becomes_a_plain_error_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, big_write: bool
) -> None:
    _disk_full(monkeypatch)

    def fill(handle: BinaryIO) -> None:
        if big_write:
            handle.write(b"x" * (4 << 20))  # larger than the buffer: reaches the file at once
        else:
            handle.write(b"x")
            handle.flush()

    with pytest.raises(SafeWriteError, match="space") as info:
        write_atomic(tmp_path / "m.bin", fill, overwrite=False)
    assert isinstance(info.value.__cause__, OSError)
    assert list(tmp_path.iterdir()) == []


def test_a_disk_failure_at_the_final_flush_is_a_plain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disk_full(monkeypatch)
    with pytest.raises(SafeWriteError, match="space"):
        write_atomic(tmp_path / "m.bin", _put(b"small"), overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_a_text_layer_works_over_the_output_handle(tmp_path: Path) -> None:
    def fill(handle: BinaryIO) -> None:
        text = io.TextIOWrapper(handle, encoding="utf-8", newline="")
        text.write("caffè\r\n")
        text.flush()
        text.detach()

    out = write_atomic(tmp_path / "t.txt", fill, overwrite=False)
    assert out.read_bytes() == "caffè\r\n".encode()


def test_a_cancellation_is_not_masked_by_a_failing_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _disk_full(monkeypatch)

    def fill(handle: BinaryIO) -> None:
        handle.write(b"pending")
        raise Cancelled

    with pytest.raises(Cancelled):
        write_atomic(tmp_path / "m.bin", fill, overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_a_foreign_oserror_inside_fill_propagates_unchanged(tmp_path: Path) -> None:
    boom = OSError(errno.EIO, "source disk failure")

    def fill(handle: BinaryIO) -> None:
        handle.write(b"half")
        raise boom

    with pytest.raises(OSError) as info:
        write_atomic(tmp_path / "m.bin", fill, overwrite=False)
    assert info.value is boom and not isinstance(info.value, SafeWriteError)
    assert list(tmp_path.iterdir()) == []


def test_a_cancellation_propagates_unchanged_and_leaves_nothing(tmp_path: Path) -> None:
    def fill(handle: BinaryIO) -> None:
        handle.write(b"half")
        raise Cancelled

    with pytest.raises(Cancelled):
        write_atomic(tmp_path / "m.bin", fill, overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_a_cancellation_keeps_the_old_file_when_overwriting(tmp_path: Path) -> None:
    dest = tmp_path / "m.bin"
    dest.write_bytes(b"old")

    def fill(_handle: BinaryIO) -> None:
        raise Cancelled

    with pytest.raises(Cancelled):
        write_atomic(dest, fill, overwrite=True)
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]
    assert dest.read_bytes() == b"old"


def test_an_existing_destination_is_refused_without_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "m.bin"
    dest.write_bytes(b"old")
    with pytest.raises(SafeWriteError, match="already exists"):
        write_atomic(dest, _put(b"new"), overwrite=False)
    assert dest.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


def test_an_existing_destination_is_replaced_with_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "m.bin"
    dest.write_bytes(b"old")
    write_atomic(dest, _put(b"new"), overwrite=True)
    assert dest.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


def _spy_fsync(monkeypatch: pytest.MonkeyPatch, dest: Path) -> list[tuple[bool, bool]]:
    """Record (is a folder, destination already published) for each fsync call."""
    calls: list[tuple[bool, bool]] = []
    real = os.fsync

    def spy(fd: int) -> None:
        calls.append((stat.S_ISDIR(os.fstat(fd).st_mode), dest.exists()))
        real(fd)

    monkeypatch.setattr(os, "fsync", spy)
    return calls


def test_the_folder_is_synced_after_the_file_is_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "m.bin"
    calls = _spy_fsync(monkeypatch, dest)
    write_atomic(dest, _put(b"x"), overwrite=False)
    assert calls == [(False, False), (True, True)]


@pytest.mark.parametrize("code", [errno.EINVAL, errno.ENOTSUP])
def test_a_file_system_without_folder_sync_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    real = os.fsync

    def fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(code, "not supported")
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    out = write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    assert out.read_bytes() == b"x"


def test_a_platform_without_directory_descriptors_is_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(os, "O_DIRECTORY")
    out = write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    assert out.read_bytes() == b"x"


def test_another_folder_sync_failure_is_reported_but_the_file_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = os.fsync

    def fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EIO, "Input/output error")
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    with pytest.raises(SafeWriteError, match="may not be safe after a crash") as info:
        write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    assert "was written" in str(info.value)
    assert "check" in str(info.value).lower()
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


def _refuse_folder_open(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    real = os.open

    def opener(path: str | os.PathLike[str], flags: int, *args: int) -> int:
        if flags & os.O_DIRECTORY:
            raise OSError(code, os.strerror(code))
        return real(path, flags, *args)

    monkeypatch.setattr(os, "open", opener)


def test_a_folder_that_cannot_be_opened_for_sync_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_folder_open(monkeypatch, errno.EIO)
    with pytest.raises(SafeWriteError, match="may not be safe after a crash"):
        write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    assert (tmp_path / "m.bin").exists()


def test_a_folder_that_may_not_be_opened_counts_as_unable_to_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _refuse_folder_open(monkeypatch, errno.EACCES)  # a folder we can write in but not open
    out = write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    assert out.read_bytes() == b"x"


def test_a_name_over_the_limit_reports_its_own_length_not_the_partial(tmp_path: Path) -> None:
    name_max = os.pathconf(tmp_path, "PC_NAME_MAX")
    target = tmp_path / ("a" * name_max + ".bin")
    with pytest.raises(SafeWriteError, match="too long") as info:
        write_atomic(target, _put(b"x"), overwrite=False)
    assert "temporary" not in str(info.value) and str(name_max) in str(info.value)
    with pytest.raises(SafeWriteError, match="too long"):
        check_destination(target, overwrite=False, suffix=".bin")  # before any file system call
    assert list(tmp_path.iterdir()) == []


def test_a_name_too_long_for_the_partial_fails_clearly(tmp_path: Path) -> None:
    name_max = os.pathconf(tmp_path, "PC_NAME_MAX")
    target = tmp_path / ("a" * (name_max - 10) + ".bin")  # fine alone, too long with the partial
    with pytest.raises(SafeWriteError, match="too long") as info:
        write_atomic(target, _put(b"x"), overwrite=False)
    assert "shorter" in str(info.value) and "temporary" in str(info.value)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("broken", ["raises", "missing"])
def test_the_name_limit_falls_back_to_a_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: str
) -> None:
    if broken == "missing":
        monkeypatch.delattr(os, "pathconf")
    else:

        def boom(*_a: object) -> int:
            raise OSError(errno.EINVAL, "no limit")

        monkeypatch.setattr(os, "pathconf", boom)
    assert write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False).exists()
    with pytest.raises(SafeWriteError, match="too long"):
        write_atomic(tmp_path / ("a" * 250 + ".bin"), _put(b"x"), overwrite=False)


def test_a_multibyte_name_is_measured_in_bytes(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError, match="too long"):
        write_atomic(tmp_path / ("é" * 120 + ".bin"), _put(b"x"), overwrite=False)


def test_failure_creating_the_partial_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object) -> int:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "open", boom)
    with pytest.raises(SafeWriteError, match="permission"):
        write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)


def test_the_destination_check_needs_a_suffix_and_stays_neutral(tmp_path: Path) -> None:
    assert check_destination(tmp_path / "a.SAFETENSORS", overwrite=False, suffix=".safetensors")
    with pytest.raises(SafeWriteError) as info:
        check_destination(tmp_path / "a.bin", overwrite=False, suffix=".safetensors")
    text = str(info.value)
    assert "the file name must end in .safetensors" in text
    assert "export" not in text and "census" not in text


def _make(tmp_path: Path, names: list[str]) -> None:
    for name in names:
        (tmp_path / name).write_bytes(b"stale")


def test_leftover_partials_match_names_exactly_and_sorted(tmp_path: Path) -> None:
    hex_b, hex_a = "b" * 16, "a" * 16
    mine = [f"m[1].safetensors.{hex_b}.partial", f"m[1].safetensors.{hex_a}.partial"]
    others = [
        "m[1].safetensors",
        "m[1].safetensors.partial",
        f"m1.safetensors.{hex_a}.partial",  # what the glob would also match
        "m[1].safetensors.zzzzzzzzzzzzzzzz.partial",
        f"m[1].safetensors.{'a' * 15}.partial",
        f"m[1].safetensors.{'a' * 17}.partial",
        f"m[1].safetensors.{'A' * 16}.partial",
        f"x.m[1].safetensors.{hex_a}.partial",
        f"m[1].safetensors.{hex_a}.partial.bak",
        f".m[1].safetensors.{hex_a}.partial",
    ]
    _make(tmp_path, mine + others)
    (tmp_path / f"m[1].safetensors.{'c' * 16}.partial").mkdir()  # a folder is not a partial
    found = leftover_partials(tmp_path / "m[1].safetensors")
    assert found == tuple(tmp_path / n for n in sorted(mine))


def test_leftover_partials_delete_nothing(tmp_path: Path) -> None:
    names = [f"m.bin.{'1' * 16}.partial", "m.bin"]
    _make(tmp_path, names)
    leftover_partials(tmp_path / "m.bin")
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(names)


def test_leftover_partials_is_empty_when_there_are_none(tmp_path: Path) -> None:
    assert leftover_partials(tmp_path / "m.bin") == ()


def test_leftover_partials_of_a_missing_folder_is_empty(tmp_path: Path) -> None:
    assert leftover_partials(tmp_path / "no" / "m.bin") == ()


def test_leftover_partials_of_an_unreadable_folder_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object) -> None:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(os, "scandir", boom)
    with pytest.raises(SafeWriteError, match="could not be read"):
        leftover_partials(tmp_path / "m.bin")


@pytest.mark.parametrize("layer", ["_RawFile", "_OutputHandle"])
def test_a_failure_wrapping_the_descriptor_closes_it_and_removes_the_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, layer: str
) -> None:
    opened: list[int] = []
    real_open = os.open

    def spy_open(path: str | os.PathLike[str], *args: int, **kwargs: int) -> int:
        fd = real_open(path, *args, **kwargs)
        opened.append(fd)
        return fd

    def broken(*_a: object, **_k: object) -> None:
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(os, "open", spy_open)
    monkeypatch.setattr(atomic_file, layer, broken)
    with pytest.raises(SafeWriteError, match="could not be written"):
        write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    (fd,) = opened
    with pytest.raises(OSError) as closed:
        os.fstat(fd)  # the descriptor was closed
    assert closed.value.errno == errno.EBADF  # not the text: it follows the language of the system
    assert list(tmp_path.iterdir()) == []


def test_any_other_failure_wrapping_the_descriptor_also_cleans_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_a: object, **_k: object) -> None:
        raise ValueError("bad descriptor")

    monkeypatch.setattr(atomic_file, "_OutputHandle", broken)
    with pytest.raises(ValueError, match="bad descriptor"):
        write_atomic(tmp_path / "m.bin", _put(b"x"), overwrite=False)
    assert list(tmp_path.iterdir()) == []


def _no_links(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise PermissionError(errno.EPERM, "Operation not permitted")

    monkeypatch.setattr(os, "link", refuse)


def test_without_hard_links_the_publish_falls_back_to_a_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_links(monkeypatch)
    out = write_atomic(tmp_path / "m.bin", _put(b"new"), overwrite=False)
    assert out.read_bytes() == b"new"
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


def test_without_hard_links_an_existing_destination_is_still_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _no_links(monkeypatch)
    dest = tmp_path / "m.bin"
    dest.write_bytes(b"old")
    with pytest.raises(SafeWriteError, match="already exists"):
        write_atomic(dest, _put(b"new"), overwrite=False)
    assert dest.read_bytes() == b"old"
    assert [p.name for p in tmp_path.iterdir()] == ["m.bin"]


def test_a_leftover_of_a_killed_run_is_found_and_does_not_block_a_new_write(
    tmp_path: Path,
) -> None:
    leftover = tmp_path / f"m.bin.{'0f' * 8}.partial"
    leftover.write_bytes(b"half of a killed merge")
    target = tmp_path / "m.bin"
    assert leftover_partials(target) == (leftover,)
    write_atomic(target, _put(b"done"), overwrite=False)
    assert target.read_bytes() == b"done"
    assert leftover_partials(target) == (leftover,)  # still there: nothing deletes it
    assert leftover.read_bytes() == b"half of a killed merge"


def test_a_partial_that_cannot_be_removed_after_publishing_is_no_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_self: Path, missing_ok: bool = False) -> None:
        raise PermissionError(errno.EACCES, "denied")

    monkeypatch.setattr(Path, "unlink", refuse)
    target = tmp_path / "m.bin"
    assert write_atomic(target, _put(b"x"), overwrite=False).read_bytes() == b"x"
    monkeypatch.undo()
    assert len(leftover_partials(target)) == 1  # the caller can tell the user about it
