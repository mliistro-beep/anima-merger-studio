"""check_csv_destination: the early check of the CSV file name, before anything is scanned."""

import os
from pathlib import Path

import pytest

from anima_merger.core.inspect import check_csv_destination
from anima_merger.core.safe_write import SafeWriteError


def test_a_good_destination_is_returned_as_an_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert check_csv_destination(Path("out.CSV"), overwrite=False) == tmp_path / "out.CSV"
    assert list(tmp_path.iterdir()) == []  # nothing is created


@pytest.mark.parametrize("name", ["out.txt", "out", "m.safetensors"])
def test_the_name_must_end_in_csv(tmp_path: Path, name: str) -> None:
    with pytest.raises(SafeWriteError, match=r"\.csv"):
        check_csv_destination(tmp_path / name, overwrite=True)


def test_the_folder_must_exist(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError, match="folder"):
        check_csv_destination(tmp_path / "no" / "out.csv", overwrite=True)


def test_a_link_is_refused(tmp_path: Path) -> None:
    (tmp_path / "t.csv").write_text("x")
    (tmp_path / "l.csv").symlink_to(tmp_path / "t.csv")
    with pytest.raises(SafeWriteError, match="link"):
        check_csv_destination(tmp_path / "l.csv", overwrite=True)


def test_a_folder_is_refused(tmp_path: Path) -> None:
    (tmp_path / "d.csv").mkdir()
    with pytest.raises(SafeWriteError, match="destination is a folder"):
        check_csv_destination(tmp_path / "d.csv", overwrite=True)


def test_a_special_file_is_refused(tmp_path: Path) -> None:
    os.mkfifo(tmp_path / "p.csv")
    with pytest.raises(SafeWriteError, match="regular"):
        check_csv_destination(tmp_path / "p.csv", overwrite=True)


def test_an_existing_file_needs_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "out.csv"
    dest.write_text("old")
    with pytest.raises(SafeWriteError, match="already exists"):
        check_csv_destination(dest, overwrite=False)
    assert check_csv_destination(dest, overwrite=True) == dest
    assert dest.read_text() == "old"
