"""The files `blocks` writes next to the cells: a file that is not ours is never replaced."""

import os
import stat
from pathlib import Path
from typing import BinaryIO

import pytest

from anima_merger.preview.blocks_files import (
    CSV_KIND,
    DIFF_KIND,
    DIFF_MARK,
    MARK_KEY,
    PNG_SIGNATURE,
    BlocksFileError,
    write_file,
)
from anima_merger.preview.blocks_scores import CSV_HEADER
from anima_merger.preview.grid_sheet_files import HEAD_BYTES
from tests.unit.png_helpers import chunk, png

OURS_PNG = png()
OURS_CSV = (CSV_HEADER + "\n1,ref,,,0.000,0.00,0.0000\n").encode()


def test_a_new_file_is_written_through_its_partial_and_is_private(tmp_path: Path) -> None:
    final = tmp_path / "diff_02.png"

    write_file(final, OURS_PNG, DIFF_KIND)

    assert final.read_bytes() == OURS_PNG
    assert not (tmp_path / "diff_02.png.partial").exists()
    assert stat.S_IMODE(final.stat().st_mode) == 0o600


@pytest.mark.parametrize(
    ("kind", "old"), [(DIFF_KIND, OURS_PNG), (CSV_KIND, OURS_CSV)], ids=["diff", "csv"]
)
def test_our_own_earlier_file_is_replaced(tmp_path: Path, kind: object, old: bytes) -> None:
    final = tmp_path / "file"
    final.write_bytes(old)

    write_file(final, old + b"new", kind)  # type: ignore[arg-type]

    assert final.read_bytes() == old + b"new"


@pytest.mark.parametrize("kind", [DIFF_KIND, CSV_KIND], ids=["diff", "csv"])
def test_a_file_folder_or_link_that_is_not_ours_is_never_replaced(
    tmp_path: Path, kind: object
) -> None:
    final = tmp_path / "file"
    for make in (
        lambda: final.write_bytes(b"theirs"),
        lambda: final.write_bytes(b""),
        lambda: final.mkdir(),
        lambda: final.symlink_to(tmp_path / "elsewhere"),
    ):
        make()
        with pytest.raises(BlocksFileError, match="did not make"):
            write_file(final, b"x", kind)  # type: ignore[arg-type]
        assert not final.is_file() or final.read_bytes() in (b"theirs", b"")
        if final.is_dir():
            final.rmdir()
        else:
            final.unlink()
    assert not (tmp_path / "file.partial").exists()


def test_a_png_of_the_user_with_the_name_of_a_difference_is_kept(tmp_path: Path) -> None:
    final = tmp_path / "diff_02.png"
    final.write_bytes(PNG_SIGNATURE + b"\x00" * 100)

    with pytest.raises(BlocksFileError, match="diff_02.png"):
        write_file(final, OURS_PNG, DIFF_KIND)

    assert final.read_bytes() == PNG_SIGNATURE + b"\x00" * 100


@pytest.mark.parametrize(
    ("kind", "stale"), [(DIFF_KIND, OURS_PNG), (CSV_KIND, OURS_CSV)], ids=["diff", "csv"]
)
def test_the_unfinished_file_of_a_stopped_run_is_replaced_when_it_carries_our_mark(
    tmp_path: Path, kind: object, stale: bytes
) -> None:
    final = tmp_path / "file"
    (tmp_path / "file.partial").write_bytes(stale)

    write_file(final, b"fresh", kind)  # type: ignore[arg-type]

    assert final.read_bytes() == b"fresh" and not (tmp_path / "file.partial").exists()


@pytest.mark.parametrize(
    ("kind", "stale"),
    [
        (DIFF_KIND, b""),
        (DIFF_KIND, PNG_SIGNATURE[:3]),
        (DIFF_KIND, PNG_SIGNATURE),
        (DIFF_KIND, OURS_PNG[:40]),  # cut before the end of the text chunk
        (CSV_KIND, b""),
        (CSV_KIND, CSV_HEADER.encode()[:7]),
        (CSV_KIND, CSV_HEADER.encode()),  # no line end: not the exact header line
        (CSV_KIND, b"x" + OURS_CSV),
    ],
)
def test_an_unfinished_file_without_our_mark_is_refused_and_kept(
    tmp_path: Path, kind: object, stale: bytes
) -> None:
    final = tmp_path / "file"
    partial = tmp_path / "file.partial"
    partial.write_bytes(stale)

    with pytest.raises(BlocksFileError, match=r"file\.partial.*Remove or move it"):
        write_file(final, b"fresh", kind)  # type: ignore[arg-type]

    assert partial.read_bytes() == stale and not final.exists()


def test_a_partial_that_is_not_ours_is_kept_and_named(tmp_path: Path) -> None:
    partial = tmp_path / "blocks.csv.partial"
    partial.write_bytes(b"my notes")

    with pytest.raises(BlocksFileError, match=r"blocks\.csv\.partial"):
        write_file(tmp_path / "blocks.csv", b"x", CSV_KIND)

    assert partial.read_bytes() == b"my notes" and not (tmp_path / "blocks.csv").exists()
    partial.unlink()
    partial.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(BlocksFileError, match=r"blocks\.csv\.partial"):
        write_file(tmp_path / "blocks.csv", b"x", CSV_KIND)


FOREIGN_PNGS = {
    "mark in another key": png(key=b"Comment"),
    "mark in the pixels": png(chunk(b"IDAT", DIFF_MARK), mark=None),
    "mark in a chunk that is not text": png(
        chunk(b"zTXt", MARK_KEY + b"\0" + DIFF_MARK), mark=None
    ),
    "mark with more text": png(mark=DIFF_MARK + b" and more"),
    "mark only as raw bytes": PNG_SIGNATURE + b"\x00" * 20 + MARK_KEY + b"\0" + DIFF_MARK,
    "mark after the first bytes": png(
        chunk(b"IDAT", b"\0" * HEAD_BYTES), chunk(b"tEXt", MARK_KEY + b"\0" + DIFF_MARK), mark=None
    ),
}


@pytest.mark.parametrize("data", FOREIGN_PNGS.values(), ids=FOREIGN_PNGS.keys())
def test_only_a_text_chunk_software_with_the_mark_makes_a_png_ours(
    tmp_path: Path, data: bytes
) -> None:
    final = tmp_path / "diff_02.png"
    final.write_bytes(data)

    with pytest.raises(BlocksFileError, match="did not make"):
        write_file(final, OURS_PNG, DIFF_KIND)

    assert final.read_bytes() == data


def test_a_png_with_the_mark_after_other_chunks_is_ours(tmp_path: Path) -> None:
    final = tmp_path / "diff_02.png"
    final.write_bytes(
        PNG_SIGNATURE
        + chunk(b"IHDR", b"\0" * 13)
        + chunk(b"tEXt", b"Title\0other")
        + chunk(b"tEXt", MARK_KEY + b"\0" + DIFF_MARK)
    )

    write_file(final, b"new", DIFF_KIND)

    assert final.read_bytes() == b"new"


def test_a_partial_taken_again_while_it_is_cleared_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.preview.script_run import PartialExists

    (tmp_path / "blocks.csv.partial").write_bytes(OURS_CSV)

    def taken(partial: Path) -> None:
        raise PartialExists(str(partial))

    monkeypatch.setattr("anima_merger.preview.blocks_files.create_partial", taken)

    with pytest.raises(BlocksFileError, match=r"blocks\.csv\.partial.*Remove or move"):
        write_file(tmp_path / "blocks.csv", b"x", CSV_KIND)


def test_a_folder_that_cannot_be_written_says_what_to_check(tmp_path: Path) -> None:
    with pytest.raises(BlocksFileError, match="free space"):
        write_file(tmp_path / "missing" / "blocks.csv", b"x", CSV_KIND)


def test_a_failed_write_leaves_no_partial_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(_source: object, _target: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "link", fail)
    monkeypatch.setattr(os, "rename", fail)

    with pytest.raises(BlocksFileError, match="free space"):
        write_file(tmp_path / "blocks.csv", b"x", CSV_KIND)

    assert list(tmp_path.iterdir()) == []


def test_a_failed_replacement_of_our_file_keeps_it_and_leaves_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    final = tmp_path / "blocks.csv"
    final.write_bytes(OURS_CSV)

    def fail(_source: object, _target: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", fail)

    with pytest.raises(BlocksFileError, match="No space left"):
        write_file(final, b"x", CSV_KIND)

    assert [p.name for p in tmp_path.iterdir()] == ["blocks.csv"]
    assert final.read_bytes() == OURS_CSV


def test_an_error_without_a_text_is_shown_by_its_own_description(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    final = tmp_path / "blocks.csv"
    final.write_bytes(OURS_CSV)

    def vanish_and_fail(source: object, _target: object) -> None:
        os.unlink(str(source))  # the partial is gone when the cleanup looks for it
        raise OSError("odd failure")

    monkeypatch.setattr(os, "replace", vanish_and_fail)

    with pytest.raises(BlocksFileError, match="odd failure"):
        write_file(final, b"x", CSV_KIND)


def test_a_file_system_without_hard_links_still_gives_the_file_its_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_links(_source: object, _target: object) -> None:
        raise OSError(1, "Operation not permitted")

    monkeypatch.setattr(os, "link", no_links)

    write_file(tmp_path / "blocks.csv", b"x", CSV_KIND)

    assert (tmp_path / "blocks.csv").read_bytes() == b"x"
    assert [p.name for p in tmp_path.iterdir()] == ["blocks.csv"]


def test_a_file_that_takes_the_name_just_before_it_is_given_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    final = tmp_path / "blocks.csv"
    real_link = os.link

    def take_then_link(source: str, target: str) -> None:
        final.write_bytes(b"theirs")  # after the check, before the name is given
        real_link(source, target)

    monkeypatch.setattr(os, "link", take_then_link)

    with pytest.raises(BlocksFileError, match="did not make"):
        write_file(final, b"x", CSV_KIND)

    assert final.read_bytes() == b"theirs" and not (tmp_path / "blocks.csv.partial").exists()


def test_a_file_that_took_the_name_meanwhile_is_not_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    final = tmp_path / "blocks.csv"
    import anima_merger.preview.blocks_files as module
    from anima_merger.preview.script_run import create_partial as real

    def create_then_take(partial: Path) -> BinaryIO:
        handle = real(partial)
        final.write_bytes(b"theirs")  # appears between the check and the rename
        return handle

    monkeypatch.setattr(module, "create_partial", create_then_take)

    with pytest.raises(BlocksFileError, match="did not make"):
        write_file(final, b"x", CSV_KIND)

    assert final.read_bytes() == b"theirs" and not (tmp_path / "blocks.csv.partial").exists()
