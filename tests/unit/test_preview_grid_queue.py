"""The queue file of `grid --queue`: one grid per line, read as untrusted text."""

import os
from pathlib import Path

import pytest

from anima_merger.preview.grid_axes import MAX_QUEUE_LINES
from anima_merger.preview.grid_queue import (
    MAX_QUEUE_BYTES,
    QueueError,
    QueueLine,
    parse_queue_text,
    read_queue_files,
)


def test_each_line_is_split_like_a_shell_would_with_quotes() -> None:
    lines = parse_queue_text('--model a.safetensors --prompt "a red cat" --out g1\n', "q.txt")

    assert lines == (
        QueueLine("q.txt", 1, ("--model", "a.safetensors", "--prompt", "a red cat", "--out", "g1")),
    )


def test_blank_lines_and_comments_are_ignored_and_line_numbers_stay_true() -> None:
    text = "# my grids\n\n   \n--out a  # the first\n\t# indented comment\n--out b\r\n"

    lines = parse_queue_text(text, "q.txt")

    assert [(line.number, line.arguments) for line in lines] == [
        (4, ("--out", "a")),
        (6, ("--out", "b")),
    ]


def test_a_hash_inside_quotes_is_part_of_the_text() -> None:
    (line,) = parse_queue_text("--prompt 'a #1 cat' --out g\n", "q.txt")

    assert line.arguments[1] == "a #1 cat"


def test_a_quote_that_is_not_closed_names_the_file_and_line() -> None:
    with pytest.raises(QueueError, match=r"q\.txt, line 2: .*quote"):
        parse_queue_text("--out a\n--prompt 'oops --out b\n", "q.txt")


@pytest.mark.parametrize("char", ["\x00", "\x1b", "\x07", "‮", " ", "\x85"])
def test_a_control_or_invisible_character_is_refused_with_the_line(char: str) -> None:
    with pytest.raises(QueueError, match=r"q\.txt, line 1: .*control or invisible"):
        parse_queue_text(f"--prompt a{char}b --out g\n", "q.txt")


def test_a_tab_is_a_space_and_a_byte_order_mark_is_dropped() -> None:
    (line,) = parse_queue_text("﻿--out\tg\n", "q.txt")

    assert line.arguments == ("--out", "g")


def test_the_command_name_must_not_be_written_in_the_line() -> None:
    for text in ("grid --out g", "anima-merger grid --out g"):
        with pytest.raises(QueueError, match=r"q\.txt, line 1: .*without 'anima-merger grid'"):
            parse_queue_text(text, "q.txt")


def test_a_queue_has_at_most_50_grids() -> None:
    ok = "".join(f"--out g{n}\n" for n in range(MAX_QUEUE_LINES))
    assert len(parse_queue_text(ok, "q.txt")) == MAX_QUEUE_LINES

    with pytest.raises(QueueError, match=r"q\.txt, line 51: .*at most 50"):
        parse_queue_text(ok + "--out more\n", "q.txt")


def test_the_files_are_read_in_order_and_the_limit_counts_all_of_them(tmp_path: Path) -> None:
    one = tmp_path / "one.txt"
    two = tmp_path / "two.txt"
    one.write_text("--out a\n" * 30)
    two.write_text("--out b\n" * 30)

    lines = read_queue_files([one])
    assert [line.file for line in lines] == [str(one)] * 30

    with pytest.raises(QueueError, match=r"two\.txt, line 21: .*at most 50"):
        read_queue_files([one, two])


def test_a_file_that_is_not_utf8_is_refused_with_advice(tmp_path: Path) -> None:
    bad = tmp_path / "q.txt"
    bad.write_bytes(b"--prompt \xff\xfe --out g\n")

    with pytest.raises(QueueError, match="not UTF-8 text.*Save it as UTF-8"):
        read_queue_files([bad])


def test_a_file_that_is_missing_too_large_or_not_a_file_is_refused(tmp_path: Path) -> None:
    big = tmp_path / "big.txt"
    big.write_bytes(b"#" * (MAX_QUEUE_BYTES + 1))
    link = tmp_path / "link.txt"
    link.symlink_to(big)
    fifo = tmp_path / "fifo.txt"
    os.mkfifo(fifo)

    with pytest.raises(QueueError, match="too large"):
        read_queue_files([big])
    for path in (tmp_path / "missing.txt", link, fifo, tmp_path):
        with pytest.raises(QueueError, match="queue file cannot be read"):
            read_queue_files([path])


def test_a_queue_with_no_grid_in_it_is_refused(tmp_path: Path) -> None:
    empty = tmp_path / "q.txt"
    empty.write_text("# nothing here\n\n")

    with pytest.raises(QueueError, match="no grid"):
        read_queue_files([empty])


def test_a_hash_in_the_middle_of_a_word_is_kept() -> None:
    (line,) = parse_queue_text("--prompt cat#1 --out d\n", "q.txt")

    assert line.arguments == ("--prompt", "cat#1", "--out", "d")


def test_a_hash_inside_double_quotes_is_kept() -> None:
    (line,) = parse_queue_text('--prompt "x # y" --out d\n', "q.txt")

    assert line.arguments == ("--prompt", "x # y", "--out", "d")


def test_a_note_after_whitespace_is_dropped() -> None:
    (line,) = parse_queue_text("--out d  # note 'unclosed\n", "q.txt")

    assert line.arguments == ("--out", "d")


def test_a_trailing_backslash_is_said_in_the_message() -> None:
    with pytest.raises(QueueError, match="ends with a backslash"):
        parse_queue_text("--out d\\\n", "q.txt")


def test_an_escaped_quote_or_space_does_not_end_the_text_before_a_hash() -> None:
    (line,) = parse_queue_text('--prompt "say \\"hi\\" # x" --out a\\ b # note\n', "q.txt")

    assert line.arguments == ("--prompt", 'say "hi" # x', "--out", "a b")
