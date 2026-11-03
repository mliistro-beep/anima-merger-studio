"""write_csv: validation of the destination, exclusive partial file, safe publishing."""

import csv
import os
from pathlib import Path

import pytest

from anima_merger.core.inspect import (
    CSV_COLUMNS,
    FileKind,
    FileReport,
    InspectResult,
    check_csv_destination,
    csv_export,
    write_csv,
)
from anima_merger.core.safe_write import SafeWriteError


def _result(*paths: Path) -> InspectResult:
    reports = tuple(
        FileReport(
            path=p, size_bytes=1, tensor_count=0, kind=FileKind.UNREADABLE, group="unreadable"
        )
        for p in paths
    )
    return InspectResult(reports=reports, skipped_links=(), ignored=(), unreadable_folders=())


def _read(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.reader(handle))


def test_writes_utf8_without_bom_and_returns_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "日本語.safetensors"
    out = write_csv(_result(src), Path("out.csv"))
    assert out == tmp_path / "out.csv"
    assert out.is_absolute()
    raw = out.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert "日本語".encode() in raw
    rows = _read(out)
    assert tuple(rows[0]) == CSV_COLUMNS
    assert rows[1][0] == str(src)
    assert not (tmp_path / "out.csv.partial").exists()


def test_extension_is_case_insensitive(tmp_path: Path) -> None:
    assert write_csv(_result(), tmp_path / "A.CSV").exists()


@pytest.mark.parametrize("name", ["out.txt", "out", "out.csv.bak"])
def test_wrong_extension_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(SafeWriteError, match=r"\.csv"):
        write_csv(_result(), tmp_path / name)
    assert list(tmp_path.iterdir()) == []


def test_safetensors_destination_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError, match="csv"):
        write_csv(_result(), tmp_path / "m.safetensors")


def test_missing_parent_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SafeWriteError, match="folder"):
        write_csv(_result(), tmp_path / "nope" / "out.csv")


def test_parent_that_is_a_file_is_refused(tmp_path: Path) -> None:
    (tmp_path / "f").write_text("x")
    with pytest.raises(SafeWriteError, match="folder"):
        write_csv(_result(), tmp_path / "f" / "out.csv")


def test_directory_destination_is_refused(tmp_path: Path) -> None:
    (tmp_path / "d.csv").mkdir()
    with pytest.raises(SafeWriteError, match="folder"):
        write_csv(_result(), tmp_path / "d.csv", overwrite=True)


def test_symlink_destination_is_refused_and_target_untouched(tmp_path: Path) -> None:
    target = tmp_path / "target.csv"
    target.write_text("keep")
    (tmp_path / "link.csv").symlink_to(target)
    with pytest.raises(SafeWriteError, match="link"):
        write_csv(_result(), tmp_path / "link.csv", overwrite=True)
    assert target.read_text() == "keep"


def test_special_file_destination_is_refused(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe.csv"
    os.mkfifo(fifo)
    with pytest.raises(SafeWriteError, match="regular"):
        write_csv(_result(), fifo, overwrite=True)


def test_inspected_file_destination_is_refused(tmp_path: Path) -> None:
    source = tmp_path / "model.csv"  # odd name, but it is an inspected source
    source.write_text("model")
    with pytest.raises(SafeWriteError, match="inspected"):
        write_csv(_result(source), source, overwrite=True)
    assert source.read_text() == "model"


def test_existing_destination_without_overwrite_is_kept(tmp_path: Path) -> None:
    dest = tmp_path / "out.csv"
    dest.write_text("old")
    with pytest.raises(SafeWriteError, match="already exists"):
        write_csv(_result(), dest)
    assert dest.read_text() == "old"
    assert not (tmp_path / "out.csv.partial").exists()


def test_overwrite_replaces(tmp_path: Path) -> None:
    dest = tmp_path / "out.csv"
    dest.write_text("old")
    write_csv(_result(), dest, overwrite=True)
    assert tuple(_read(dest)[0]) == CSV_COLUMNS
    assert not (tmp_path / "out.csv.partial").exists()


def test_an_old_leftover_partial_file_does_not_block_a_new_export(tmp_path: Path) -> None:
    leftovers = [tmp_path / "out.csv.partial", tmp_path / ".out.csv.1234.partial"]
    for leftover in leftovers:
        leftover.write_text("stale")
    dest = write_csv(_result(), tmp_path / "out.csv")
    assert tuple(_read(dest)[0]) == CSV_COLUMNS
    assert all(leftover.read_text() == "stale" for leftover in leftovers)  # not touched


def test_the_temporary_file_is_unique_visible_and_beside_the_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real_open = os.open

    def spy(path: str | os.PathLike[str], *args: int, **kwargs: int) -> int:
        seen.append(os.fspath(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    write_csv(_result(), tmp_path / "out.csv")
    write_csv(_result(), tmp_path / "out.csv", overwrite=True)
    partials = [Path(p) for p in seen if p.endswith(".partial")]
    assert len(partials) == 2 and partials[0] != partials[1]
    for partial in partials:
        assert partial.parent == tmp_path
        assert partial.name.startswith("out.csv.")


def test_the_temporary_file_gets_the_default_permissions(tmp_path: Path) -> None:
    old = os.umask(0o027)
    try:
        dest = write_csv(_result(), tmp_path / "out.csv")
    finally:
        os.umask(old)
    assert dest.stat().st_mode & 0o777 == 0o640


def test_failure_in_the_middle_of_the_write_removes_the_temporary_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_result: InspectResult) -> None:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(csv_export, "csv_rows", boom)
    with pytest.raises(OSError, match="Input/output error") as info:  # the source, not the disk
        write_csv(_result(), tmp_path / "out.csv")
    assert not isinstance(info.value, SafeWriteError)
    assert list(tmp_path.iterdir()) == []


def test_publishing_without_overwrite_keeps_a_destination_created_in_the_meantime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "out.csv"
    real_check = check_csv_destination

    def check_then_race(path: Path, *, overwrite: bool) -> Path:
        checked = real_check(path, overwrite=overwrite)
        checked.write_text("someone else")  # appears after the early check
        return checked

    monkeypatch.setattr(
        "anima_merger.core.inspect.csv_export.check_csv_destination", check_then_race
    )
    with pytest.raises(SafeWriteError, match="already exists"):
        write_csv(_result(), dest)
    assert dest.read_text() == "someone else"
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]


def test_a_file_name_that_is_not_utf8_is_written_with_hex_escapes(tmp_path: Path) -> None:
    bad = Path(os.fsdecode(b"/m/bad\xff.safetensors"))
    dest = write_csv(_result(bad), tmp_path / "out.csv")
    assert _read(dest)[1][0] == "/m/bad\\xff.safetensors"


def test_text_that_cannot_be_encoded_is_a_typed_error_with_the_cause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(csv_export, "csv_rows", lambda _result: (("bad\udcff",),))
    with pytest.raises(SafeWriteError, match="could not be encoded") as info:
        write_csv(_result(), tmp_path / "out.csv")
    assert isinstance(info.value.__cause__, UnicodeEncodeError)
    assert list(tmp_path.iterdir()) == []


def test_a_csv_module_error_is_not_reported_as_an_encoding_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Broken:
        def writerows(self, _rows: object) -> None:
            raise csv.Error("bad row")

    monkeypatch.setattr(csv, "writer", lambda _handle: Broken())
    with pytest.raises(csv.Error, match="bad row"):
        write_csv(_result(), tmp_path / "out.csv")
    assert list(tmp_path.iterdir()) == []


def test_failure_while_syncing_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_fd: int) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(SafeWriteError, match="space") as info:
        write_csv(_result(), tmp_path / "out.csv")
    assert isinstance(info.value.__cause__, OSError)
    assert list(tmp_path.iterdir()) == []


def test_failure_while_replacing_leaves_old_dest_and_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "out.csv"
    dest.write_text("old")

    def boom(*_a: object) -> None:
        raise PermissionError(13, "denied")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(SafeWriteError) as info:
        write_csv(_result(), dest, overwrite=True)
    assert isinstance(info.value.__cause__, PermissionError)
    assert dest.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]


def test_failure_while_creating_partial_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = os.open

    def boom(path: str | os.PathLike[str], *args: int, **kwargs: int) -> int:
        if os.fspath(path).endswith(".partial"):
            raise PermissionError(13, "denied")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", boom)
    with pytest.raises(SafeWriteError, match="permission"):
        write_csv(_result(), tmp_path / "out.csv")


def test_link_unsupported_falls_back_to_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_link(*_a: object, **_k: object) -> None:
        raise PermissionError(1, "not permitted")

    monkeypatch.setattr(os, "link", no_link)
    dest = write_csv(_result(), tmp_path / "out.csv")
    assert tuple(_read(dest)[0]) == CSV_COLUMNS
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]


def test_link_fallback_still_refuses_an_existing_dest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "out.csv"

    def no_link(*_a: object, **_k: object) -> None:
        raise PermissionError(1, "not permitted")

    def check_then_race(path: Path, *, overwrite: bool) -> Path:
        checked = check_csv_destination(path, overwrite=overwrite)
        checked.write_text("old")  # appears after the early check
        return checked

    monkeypatch.setattr(os, "link", no_link)
    monkeypatch.setattr(
        "anima_merger.core.inspect.csv_export.check_csv_destination", check_then_race
    )
    with pytest.raises(SafeWriteError, match="already exists"):
        write_csv(_result(), dest)
    assert dest.read_text() == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["out.csv"]
