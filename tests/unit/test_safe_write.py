"""The shared safe writer: CSV rows and plain text, a configurable suffix, protected files."""

import csv
import os
from pathlib import Path

import pytest

from anima_merger.core.inspect import CsvExportError
from anima_merger.core.safe_write import (
    SafeWriteError,
    check_destination,
    write_csv_rows,
    write_text_file,
)

ROWS = [["a", "b"], ["1,5", 'say "hi"'], ["日本語", "line\nbreak"]]


def test_the_csv_error_is_the_shared_error() -> None:
    assert CsvExportError is SafeWriteError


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


def test_a_failing_row_source_leaves_nothing_behind(tmp_path: Path) -> None:
    def rows() -> object:
        yield ["ok"]
        raise OSError(5, "Input/output error")

    with pytest.raises(SafeWriteError, match="could not be written"):
        write_csv_rows(rows(), tmp_path / "t.csv", overwrite=False, protected=())  # type: ignore[arg-type]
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
