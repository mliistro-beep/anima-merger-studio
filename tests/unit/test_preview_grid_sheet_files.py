"""The files of a sheet: the mark that says the app made it, what may be replaced, and the images
of the cells that are read."""

import os
import stat
from pathlib import Path

import pytest

from anima_merger.preview.grid_sheet_files import (
    SHEET_MARK,
    SheetError,
    check_destination,
    is_our_sheet,
    open_cell,
    open_partial,
    publish,
    with_mark,
)
from anima_merger.preview.script_run import PartialExists

SOI = b"\xff\xd8"
APP0 = b"\xff\xe0\x00\x10" + b"JFIF\x00" + b"\x00" * 9  # a segment of length 16
BODY = b"\xff\xdb\x00\x04\x00\x00\xff\xd9"


def jpeg(*, app0: bool = True) -> bytes:
    return SOI + (APP0 if app0 else b"") + BODY


def ours(*, app0: bool = True) -> bytes:
    return with_mark(jpeg(app0=app0))


def test_the_mark_goes_after_the_jfif_segment_and_is_recognized() -> None:
    data = ours()

    assert data.startswith(SOI + APP0 + b"\xff\xfe") and SHEET_MARK in data
    assert data.endswith(BODY) and is_our_sheet(data)


def test_the_mark_goes_right_after_the_start_when_there_is_no_jfif_segment() -> None:
    data = ours(app0=False)

    assert data.startswith(SOI + b"\xff\xfe") and is_our_sheet(data)


@pytest.mark.parametrize(
    "data", [b"", b"\xff", b"PNG", jpeg(), jpeg(app0=False), b"\xff\xd8\xff\xfe"]
)
def test_a_file_without_the_mark_is_not_ours(data: bytes) -> None:
    assert not is_our_sheet(data)


def test_a_comment_that_is_not_the_mark_is_not_ours() -> None:
    other = SOI + b"\xff\xfe\x00\x08hello!" + BODY

    assert not is_our_sheet(other)


def test_only_a_jpeg_can_be_marked() -> None:
    with pytest.raises(SheetError, match="not made as a JPEG"):
        with_mark(b"PNG data")


def test_a_new_name_is_free_and_our_own_sheet_may_be_replaced(tmp_path: Path) -> None:
    check_destination(tmp_path / "sheet.jpg")
    (tmp_path / "sheet.jpg").write_bytes(ours())

    check_destination(tmp_path / "sheet.jpg")


def test_a_file_that_is_not_our_sheet_is_never_replaced(tmp_path: Path) -> None:
    target = tmp_path / "sheet.jpg"
    for make in (
        lambda: target.write_bytes(jpeg()),
        lambda: target.mkdir(),
        lambda: target.symlink_to(tmp_path / "elsewhere"),
    ):
        make()
        with pytest.raises(SheetError, match="did not make"):
            check_destination(target)
        if target.is_dir():
            target.rmdir()
        else:
            target.unlink()


def test_the_partial_file_is_new_and_private(tmp_path: Path) -> None:
    final = tmp_path / "sheet.jpg"

    with open_partial(final) as handle:
        handle.write(b"x")

    partial = tmp_path / "sheet.jpg.partial"
    assert partial.read_bytes() == b"x" and stat.S_IMODE(partial.stat().st_mode) == 0o600


@pytest.mark.parametrize("old", [b"", ours()])
def test_an_unfinished_sheet_of_an_earlier_run_is_replaced(tmp_path: Path, old: bytes) -> None:
    partial = tmp_path / "sheet.jpg.partial"
    partial.write_bytes(old)

    with open_partial(tmp_path / "sheet.jpg") as handle:
        handle.write(b"new")

    assert partial.read_bytes() == b"new"


@pytest.mark.parametrize("app0", [True, False])
def test_a_partial_cut_before_the_end_of_our_mark_is_replaced(tmp_path: Path, app0: bool) -> None:
    header_end = len(SOI) + (len(APP0) if app0 else 0) + 4 + len(SHEET_MARK)
    for cut in range(1, header_end):
        partial = tmp_path / "sheet.jpg.partial"
        partial.write_bytes(ours(app0=app0)[:cut])

        with open_partial(tmp_path / "sheet.jpg") as handle:
            handle.write(b"new")

        assert partial.read_bytes() == b"new", cut


@pytest.mark.parametrize(
    "foreign",
    [
        SOI + b"\xff\xdb\x00\x04",  # a JPEG with no mark that is not cut in our header
        SOI + APP0 + b"\xff\xfe\x00\x05abc",  # another comment
        SOI + APP0 + b"\xff\xfe\x00\x20Anima Merger Studio grid sheeX",  # our mark, altered
        b"\xff\xd9",
        SOI + b"\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 9 + b"\xff\xe1",
    ],
)
def test_a_partial_that_is_not_a_cut_of_our_header_is_refused_and_named(
    tmp_path: Path, foreign: bytes
) -> None:
    partial = tmp_path / "sheet.jpg.partial"
    partial.write_bytes(foreign)

    with pytest.raises(SheetError, match="sheet.jpg.partial"):
        open_partial(tmp_path / "sheet.jpg")

    assert partial.read_bytes() == foreign


def test_another_file_with_the_name_of_the_partial_is_not_touched(tmp_path: Path) -> None:
    partial = tmp_path / "sheet.jpg.partial"
    partial.write_bytes(b"mine, not a sheet")

    with pytest.raises(SheetError, match="sheet.jpg.partial"):
        open_partial(tmp_path / "sheet.jpg")

    assert partial.read_bytes() == b"mine, not a sheet"
    partial.unlink()
    partial.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(SheetError, match="sheet.jpg.partial"):
        open_partial(tmp_path / "sheet.jpg")


def test_a_partial_that_is_taken_again_while_it_is_cleared_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "sheet.jpg.partial").write_bytes(b"")

    def taken(partial: Path) -> None:
        raise PartialExists(str(partial))

    monkeypatch.setattr("anima_merger.preview.grid_sheet_files.create_partial", taken)

    with pytest.raises(SheetError, match="did not make"):
        open_partial(tmp_path / "sheet.jpg")


def test_the_folder_must_be_writable(tmp_path: Path) -> None:
    with pytest.raises(SheetError, match="cannot be written"):
        open_partial(tmp_path / "missing-folder" / "sheet.jpg")


def test_publish_gives_the_name_and_replaces_only_our_own_sheet(tmp_path: Path) -> None:
    final = tmp_path / "sheet.jpg"
    final.write_bytes(ours())
    partial = tmp_path / "sheet.jpg.partial"
    partial.write_bytes(b"new sheet")

    publish(partial, final)

    assert final.read_bytes() == b"new sheet" and not partial.exists()


def test_publish_refuses_a_file_that_appeared_meanwhile_and_keeps_the_partial(
    tmp_path: Path,
) -> None:
    final = tmp_path / "sheet.jpg"
    final.write_bytes(b"theirs")
    partial = tmp_path / "sheet.jpg.partial"
    partial.write_bytes(b"new sheet")

    with pytest.raises(SheetError, match="did not make"):
        publish(partial, final)

    assert final.read_bytes() == b"theirs" and partial.read_bytes() == b"new sheet"


def test_publish_says_when_the_name_cannot_be_given(tmp_path: Path) -> None:
    with pytest.raises(SheetError, match="cannot be written"):
        publish(tmp_path / "nothing.partial", tmp_path / "sheet.jpg")


def test_a_cell_is_opened_when_it_is_a_regular_file_and_not_otherwise(tmp_path: Path) -> None:
    cell = tmp_path / "cell_01.png"
    cell.write_bytes(b"png")
    (tmp_path / "cell_02.png").symlink_to(cell)
    os.mkfifo(tmp_path / "cell_03.png")
    big = tmp_path / "cell_04.png"
    big.write_bytes(b"x" * 100)

    with open_cell(cell, limit=10) as handle:
        assert handle is not None and handle.read() == b"png"
    for name in ("cell_02.png", "cell_03.png", "cell_05.png", "cell_04.png"):
        with open_cell(tmp_path / name, limit=10) as handle:
            assert handle is None


def test_plain_text_holds_no_control_invisible_or_separator_character() -> None:
    from anima_merger.core.escape import is_plain

    assert is_plain("a red cat, seed 5 é日本") and is_plain("")
    assert not any(is_plain(f"a{c}b") for c in ("\n", "\x1b", "‮", " ", "\ud800"))
