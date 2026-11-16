"""The shared safe writer: CSV rows and plain text, a configurable suffix, protected files."""

import csv
import errno
import os
from collections.abc import Iterator
from pathlib import Path
from typing import TextIO

import pytest

from anima_merger.core import atomic_file
from anima_merger.core.jobs import Cancelled
from anima_merger.core.safe_write import (
    SafeWriteError,
    check_destination,
    publish_checked,
    write_csv_rows,
    write_text_file,
)

ROWS = [["a", "b"], ["1,5", 'say "hi"'], ["日本語", "line\nbreak"]]


def test_rows_round_trip_through_csv_reader(tmp_path: Path) -> None:
    out = write_csv_rows(ROWS, tmp_path / "t.csv", overwrite=False, protected=())
    with out.open(encoding="utf-8", newline="") as handle:
        assert list(csv.reader(handle)) == ROWS
    assert [p.name for p in tmp_path.iterdir()] == ["t.csv"]


def test_a_generator_of_rows_is_consumed_lazily(tmp_path: Path) -> None:
    out = write_csv_rows((row for row in ROWS), tmp_path / "t.csv", overwrite=False, protected=())
    assert out.read_bytes().count(b"\r\n") == 3  # the break inside a cell stays a bare LF


def test_text_is_written_as_utf8_with_the_chosen_suffix(tmp_path: Path) -> None:
    out = write_text_file("caffè\n", tmp_path / "info.json", suffix=".json", overwrite=False)
    assert out.read_bytes() == "caffè\n".encode()


def test_the_suffix_is_checked_case_insensitively_and_named_in_the_error(tmp_path: Path) -> None:
    assert write_text_file("x", tmp_path / "A.TXT", suffix=".txt", overwrite=False).exists()
    with pytest.raises(SafeWriteError, match=r"\.txt"):
        write_text_file("x", tmp_path / "a.csv", suffix=".txt", overwrite=False)
    assert [p.name for p in tmp_path.iterdir()] == ["A.TXT"]


def test_check_destination_defaults_to_csv(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError, match=r"\.csv"):
        check_destination(tmp_path / "x.txt", overwrite=False)
    assert check_destination(tmp_path / "x.csv", overwrite=False) == tmp_path / "x.csv"


def test_a_protected_file_is_never_overwritten_even_through_a_link(tmp_path: Path) -> None:
    labels = tmp_path / "labels.csv"
    labels.write_text("keep")
    alias = tmp_path / "sub"
    alias.mkdir()
    (alias / "same.csv").hardlink_to(labels)
    for dest in (labels, tmp_path / "." / "labels.csv", alias / "same.csv"):
        with pytest.raises(SafeWriteError, match="inspected or input"):
            write_csv_rows(ROWS, dest, overwrite=True, protected=[labels])
    assert labels.read_text() == "keep"


def test_a_protected_path_that_does_not_exist_is_ignored(tmp_path: Path) -> None:
    out = write_csv_rows(ROWS, tmp_path / "t.csv", overwrite=False, protected=[tmp_path / "no"])
    assert out.exists()


def test_an_existing_file_needs_overwrite_and_is_then_replaced(tmp_path: Path) -> None:
    dest = tmp_path / "t.csv"
    dest.write_text("old")
    with pytest.raises(SafeWriteError, match="already exists"):
        write_csv_rows(ROWS, dest, overwrite=False, protected=())
    assert dest.read_text() == "old"
    write_csv_rows(ROWS, dest, overwrite=True, protected=())
    assert dest.read_text(encoding="utf-8").startswith("a,b")


def test_a_failing_row_source_is_not_blamed_on_the_output(tmp_path: Path) -> None:
    boom = OSError(5, "Input/output error")

    def rows() -> Iterator[list[str]]:
        yield ["ok"]
        raise boom

    with pytest.raises(OSError) as info:
        write_csv_rows(rows(), tmp_path / "t.csv", overwrite=False, protected=())
    assert info.value is boom and not isinstance(info.value, SafeWriteError)
    assert list(tmp_path.iterdir()) == []


def test_a_decode_error_from_the_row_source_is_not_an_encoding_failure(tmp_path: Path) -> None:
    def rows() -> Iterator[list[str]]:
        yield ["ok"]
        yield [b"\xff".decode("utf-8")]

    with pytest.raises(UnicodeDecodeError):
        write_csv_rows(rows(), tmp_path / "t.csv", overwrite=False, protected=())
    assert list(tmp_path.iterdir()) == []


def test_an_encode_error_raised_by_the_row_source_itself_propagates(tmp_path: Path) -> None:
    def rows() -> Iterator[list[str]]:
        yield ["ok"]
        raise UnicodeEncodeError("ascii", "é", 0, 1, "raised by the source")

    with pytest.raises(UnicodeEncodeError):
        write_csv_rows(rows(), tmp_path / "t.csv", overwrite=False, protected=())
    assert list(tmp_path.iterdir()) == []


def test_a_csv_module_error_propagates_unchanged(tmp_path: Path) -> None:
    with pytest.raises(csv.Error):
        write_csv_rows([5], tmp_path / "t.csv", overwrite=False, protected=())  # type: ignore[list-item]
    assert list(tmp_path.iterdir()) == []


def test_a_cancellation_survives_a_failing_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_self: object, _data: object) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(atomic_file._RawFile, "write", refuse)

    def fill(handle: TextIO) -> None:
        handle.write("pending text")
        raise Cancelled

    with pytest.raises(Cancelled):
        publish_checked(tmp_path / "t.csv", fill, overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_a_disk_failure_while_writing_text_is_a_plain_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_self: object, _data: object) -> int:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(atomic_file._RawFile, "write", refuse)
    with pytest.raises(SafeWriteError, match="space"):
        write_text_file("x" * 100, tmp_path / "i.txt", suffix=".txt", overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_text_that_cannot_be_encoded_leaves_nothing_behind(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError, match="encoded"):
        write_text_file("bad\udcff", tmp_path / "i.txt", suffix=".txt", overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_a_failed_sync_of_the_text_file_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(SafeWriteError, match="space"):
        write_text_file("x", tmp_path / "i.txt", suffix=".txt", overwrite=False)
    assert list(tmp_path.iterdir()) == []


def test_the_wrong_suffix_message_is_neutral(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError) as info:
        write_text_file("x", tmp_path / "a.csv", suffix=".json", overwrite=False)
    assert "the file name must end in .json" in str(info.value)
    assert "export" not in str(info.value) and "census" not in str(info.value)


def test_csv_bytes_have_no_bom_and_use_crlf(tmp_path: Path) -> None:
    out = write_csv_rows(
        [["a", "é"], ["1", "2"]], tmp_path / "t.csv", overwrite=False, protected=()
    )
    assert out.read_bytes() == b"a,\xc3\xa9\r\n1,2\r\n"


def test_the_partial_is_visible_while_writing_text(tmp_path: Path) -> None:
    seen: list[str] = []

    def fill(_handle: TextIO) -> None:
        seen.extend(os.listdir(tmp_path))

    publish_checked(tmp_path / "t.csv", fill, overwrite=False)
    assert len(seen) == 1 and seen[0].startswith("t.csv.") and seen[0].endswith(".partial")


def test_a_text_file_can_be_made_private_whatever_the_umask(tmp_path: Path) -> None:
    old = os.umask(0o000)
    try:
        out = write_text_file("x", tmp_path / "p.json", suffix=".json", overwrite=False, mode=0o600)
        plain = write_text_file("x", tmp_path / "q.json", suffix=".json", overwrite=False)
    finally:
        os.umask(old)

    assert out.stat().st_mode & 0o777 == 0o600
    assert plain.stat().st_mode & 0o777 == 0o666


def test_publish_checked_passes_the_mode_on(tmp_path: Path) -> None:
    out = publish_checked(tmp_path / "t.csv", lambda handle: None, overwrite=False, mode=0o600)

    assert out.stat().st_mode & 0o777 == 0o600
