"""Import and export of the compact weights text as a small file."""

import os
from pathlib import Path

import pytest

from anima_merger.core.weights_text import MAX_TEXT_CHARS
from anima_merger.viewmodel.weights_file import (
    WeightsFileError,
    final_weights_path,
    read_weights_file,
    save_weights_file,
)


def test_a_text_written_is_read_back(tmp_path: Path) -> None:
    written = save_weights_file("global=0.5, blocks.0-3=0.2", tmp_path / "w.txt")

    assert written == tmp_path / "w.txt"
    assert written is not None and read_weights_file(written) == "global=0.5, blocks.0-3=0.2"


def test_a_name_without_txt_gets_it(tmp_path: Path) -> None:
    written = save_weights_file("global=1", tmp_path / "weights")

    assert written is not None and written.name == "weights.txt"


def test_an_existing_file_is_replaced_because_the_dialog_asked(tmp_path: Path) -> None:
    target = tmp_path / "w.txt"
    target.write_text("old", encoding="utf-8")

    save_weights_file("global=2", target)

    assert target.read_text(encoding="utf-8") == "global=2"


def test_writing_into_a_missing_folder_is_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(WeightsFileError, match="folder"):
        save_weights_file("global=1", tmp_path / "missing" / "w.txt")


def test_a_missing_file_is_a_typed_error(tmp_path: Path) -> None:
    with pytest.raises(WeightsFileError, match="not a file"):
        read_weights_file(tmp_path / "none.txt")


def test_a_file_the_system_refuses_to_read_is_a_typed_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "w.txt"
    path.write_text("global=1", encoding="utf-8")

    def refuse(*args: object, **kwargs: object) -> int:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "open", refuse)

    with pytest.raises(WeightsFileError, match="cannot be read"):
        read_weights_file(path)


def test_a_write_the_system_refuses_is_a_typed_error(tmp_path: Path) -> None:
    folder = tmp_path / "w.txt"
    folder.mkdir()

    with pytest.raises(WeightsFileError):
        save_weights_file("global=1", folder)


def test_a_folder_is_not_a_file(tmp_path: Path) -> None:
    with pytest.raises(WeightsFileError, match="not a file"):
        read_weights_file(tmp_path)


def test_a_huge_file_is_refused_without_reading_it(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_bytes(b"a" * (MAX_TEXT_CHARS * 4 + 1))

    with pytest.raises(WeightsFileError, match="too big"):
        read_weights_file(big)


def test_a_file_that_is_not_text_is_refused(tmp_path: Path) -> None:
    binary = tmp_path / "b.txt"
    binary.write_bytes(b"\xff\xfe\x00bad")

    with pytest.raises(WeightsFileError, match="text"):
        read_weights_file(binary)


def test_the_line_ends_and_spaces_around_are_dropped(tmp_path: Path) -> None:
    path = tmp_path / "w.txt"
    path.write_text("  global=1\r\n", encoding="utf-8")

    assert read_weights_file(path) == "global=1"


def test_a_file_that_grows_after_the_size_check_is_still_refused(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_bytes(b"a" * (MAX_TEXT_CHARS * 4 + 50))

    with pytest.raises(WeightsFileError, match="too big"):
        read_weights_file(big)


def test_a_file_of_exactly_the_limit_is_read(tmp_path: Path) -> None:
    edge = tmp_path / "edge.txt"
    edge.write_bytes(b"a" * (MAX_TEXT_CHARS * 4))

    assert len(read_weights_file(edge)) == MAX_TEXT_CHARS * 4


def test_a_pipe_is_refused_without_waiting_for_a_writer(tmp_path: Path) -> None:
    fifo = tmp_path / "pipe.txt"
    os.mkfifo(fifo)

    with pytest.raises(WeightsFileError, match="not a file"):
        read_weights_file(fifo)


def test_a_file_name_without_a_suffix_is_completed_before_the_check() -> None:
    assert final_weights_path(Path("/x/w")) == Path("/x/w.txt")
    assert final_weights_path(Path("/x/w.TXT")) == Path("/x/w.TXT")
    assert final_weights_path(Path("/x/w.csv")) == Path("/x/w.csv.txt")


def test_a_name_that_becomes_an_existing_file_asks_before_replacing_it(tmp_path: Path) -> None:
    (tmp_path / "w.txt").write_text("old", encoding="utf-8")
    asked: list[Path] = []

    def yes(path: Path) -> bool:
        asked.append(path)
        return True

    written = save_weights_file("global=2", tmp_path / "w", confirm_replace=yes)

    assert asked == [tmp_path / "w.txt"]
    assert written == tmp_path / "w.txt"
    assert (tmp_path / "w.txt").read_text(encoding="utf-8") == "global=2"


def test_a_refused_replacement_leaves_the_file_alone_and_writes_nothing(tmp_path: Path) -> None:
    (tmp_path / "w.txt").write_text("old", encoding="utf-8")

    written = save_weights_file("global=2", tmp_path / "w", confirm_replace=lambda _p: False)

    assert written is None
    assert (tmp_path / "w.txt").read_text(encoding="utf-8") == "old"


def test_without_a_way_to_ask_an_unconfirmed_file_is_never_replaced(tmp_path: Path) -> None:
    (tmp_path / "w.txt").write_text("old", encoding="utf-8")

    assert save_weights_file("global=2", tmp_path / "w") is None
    assert (tmp_path / "w.txt").read_text(encoding="utf-8") == "old"


def test_the_name_the_dialog_confirmed_is_replaced_without_asking_again(tmp_path: Path) -> None:
    (tmp_path / "w.txt").write_text("old", encoding="utf-8")

    def never(path: Path) -> bool:
        raise AssertionError("asked again")

    save_weights_file("global=3", tmp_path / "w.txt", confirm_replace=never)

    assert (tmp_path / "w.txt").read_text(encoding="utf-8") == "global=3"


def test_a_new_file_is_written_without_asking(tmp_path: Path) -> None:
    def never(path: Path) -> bool:
        raise AssertionError("asked")

    written = save_weights_file("global=1", tmp_path / "fresh", confirm_replace=never)

    assert written == tmp_path / "fresh.txt"


def test_a_file_that_appears_after_the_check_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "late.txt"
    real_exists = Path.exists

    def late(self: Path, *args: object, **kwargs: object) -> bool:
        found = real_exists(self, *args, **kwargs)  # type: ignore[arg-type]
        if self == target and not found:
            target.write_text("someone else", encoding="utf-8")  # appears right after the check
        return found

    monkeypatch.setattr(Path, "exists", late)

    with pytest.raises(WeightsFileError):
        save_weights_file("global=1", tmp_path / "late")

    assert target.read_text(encoding="utf-8") == "someone else"


def test_a_path_with_a_nul_byte_is_not_a_file(tmp_path: Path) -> None:
    with pytest.raises(WeightsFileError, match="not a file"):
        read_weights_file(Path(str(tmp_path / "a") + "\x00b"))
