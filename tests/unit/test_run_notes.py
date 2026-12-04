"""The notes of a run: the files it wrote and the errors it printed, for the History."""

import sys
import threading
from collections.abc import Generator
from pathlib import Path
from types import MappingProxyType
from typing import BinaryIO

import pytest

from anima_merger.cli import print_error
from anima_merger.core.atomic_file import write_atomic
from anima_merger.core.run_notes import collecting, note_error, note_written
from anima_merger.preview.blocks_files import CSV_KIND, write_file
from anima_merger.preview.blocks_scores import CSV_HEADER
from anima_merger.preview.command import Launch
from anima_merger.preview.grid_sheet_files import publish
from anima_merger.preview.run_process import run_child


def test_nothing_is_kept_when_no_run_collects(tmp_path: Path) -> None:
    note_written(tmp_path / "a.safetensors")
    note_error("boom")
    with collecting() as notes:
        pass
    assert notes.written == ()
    assert notes.errors == ()


def test_the_written_files_and_errors_of_the_run_are_kept_in_order(tmp_path: Path) -> None:
    with collecting() as notes:
        note_written(tmp_path / "b.png")
        note_written(tmp_path / "a.safetensors")
        note_error("first")
        note_error("second")
    assert notes.written == (tmp_path / "b.png", tmp_path / "a.safetensors")
    assert notes.errors == ("first", "second")


def test_a_file_written_twice_is_kept_once(tmp_path: Path) -> None:
    with collecting() as notes:
        note_written(tmp_path / "a.csv")
        note_written(tmp_path / "a.csv")
    assert notes.written == (tmp_path / "a.csv",)


def test_a_relative_path_is_kept_as_a_full_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with collecting() as notes:
        note_written(Path("out") / ".." / "x.png")
    assert notes.written == (tmp_path / "x.png",)


def test_notes_after_the_run_are_not_kept(tmp_path: Path) -> None:
    with collecting() as notes:
        note_written(tmp_path / "in.png")
    note_written(tmp_path / "after.png")
    assert notes.written == (tmp_path / "in.png",)


def test_an_inner_run_does_not_steal_the_notes_of_the_outer_one(tmp_path: Path) -> None:
    with collecting() as outer:
        with collecting() as inner:
            note_written(tmp_path / "inner.png")
        note_written(tmp_path / "outer.png")
    assert inner.written == (tmp_path / "inner.png",)
    assert outer.written == (tmp_path / "inner.png", tmp_path / "outer.png")


def test_the_number_of_notes_is_limited(tmp_path: Path) -> None:
    from anima_merger.core import run_notes

    with collecting() as notes:
        for n in range(run_notes.MAX_NOTES + 5):
            note_written(tmp_path / f"{n}.png")
            note_error(f"error {n}")
    assert len(notes.written) == run_notes.MAX_NOTES
    assert len(notes.errors) == run_notes.MAX_NOTES
    assert notes.written_dropped == 5


def test_notes_from_another_thread_are_kept(tmp_path: Path) -> None:
    with collecting() as notes:
        worker = threading.Thread(target=note_written, args=(tmp_path / "t.png",))
        worker.start()
        worker.join()
    assert notes.written == (tmp_path / "t.png",)


def _one_byte(handle: BinaryIO) -> None:
    handle.write(b"x")


def test_a_file_published_by_write_atomic_is_noted(tmp_path: Path) -> None:
    target = tmp_path / "out.bin"
    with collecting() as notes:
        write_atomic(target, _one_byte, overwrite=False)
    assert notes.written == (target,)


def test_a_failed_write_atomic_notes_nothing(tmp_path: Path) -> None:
    def fail(_handle: object) -> None:
        raise RuntimeError("stop")

    with collecting() as notes, pytest.raises(RuntimeError):
        write_atomic(tmp_path / "out.bin", fail, overwrite=False)
    assert notes.written == ()


def test_the_files_the_generation_script_announces_are_noted() -> None:
    lines = [
        "IMAGE: /x/a.png",
        "SHEET: /x/sheet.jpg",
        "DIFF: /x/diff_01.png",
        "CSV: /x/blocks.csv",
        "KEPT: /x/b.png.partial",
    ]
    with collecting() as notes:
        run_child(lambda _launch: _Child(lines), _LAUNCH, lambda _event: None)
    assert notes.written == tuple(
        Path(p) for p in ("/x/a.png", "/x/sheet.jpg", "/x/diff_01.png", "/x/blocks.csv")
    )


def test_a_blocks_file_written_is_noted(tmp_path: Path) -> None:
    final = tmp_path / "blocks.csv"
    with collecting() as notes:
        write_file(final, (CSV_HEADER + "\n").encode(), CSV_KIND)
    assert notes.written == (final,)


def test_a_grid_sheet_published_is_noted(tmp_path: Path) -> None:
    final = tmp_path / "sheet.jpg"
    partial = tmp_path / "sheet.jpg.partial"
    partial.write_bytes(b"new sheet")
    with collecting() as notes:
        publish(partial, final)
    assert notes.written == (final,)


def test_an_error_printed_by_the_command_line_is_noted(capsys: pytest.CaptureFixture[str]) -> None:
    with collecting() as notes:
        print_error("the file is missing")
    assert notes.errors == ("the file is missing",)
    assert "the file is missing" in capsys.readouterr().err


class _Child:
    def __init__(self, output: list[str]) -> None:
        self._output = output

    def lines(self) -> Generator[str]:
        yield from self._output

    def wait(self) -> int:
        return 0

    def stop(self, grace_s: float) -> None:
        raise AssertionError(grace_s)


_LAUNCH = Launch(Path(sys.executable), (), MappingProxyType({}), Path.cwd())


def test_a_path_that_cannot_be_made_full_is_not_kept_and_raises_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def gone(_path: object) -> str:
        raise FileNotFoundError("the working folder was removed")

    monkeypatch.setattr("anima_merger.core.run_notes.os.path.abspath", gone)
    with collecting() as notes:
        note_written("relative.safetensors")
    assert notes.written == ()
