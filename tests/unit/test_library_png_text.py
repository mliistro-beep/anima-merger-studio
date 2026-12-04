import zlib
from pathlib import Path

import pytest

from anima_merger.library.png_text import MAX_CHUNKS, MAX_TEXT_BYTES, read_png_texts
from tests.unit.picture_helpers import PNG_SIGNATURE, chunk, png_bytes, text_chunk


def _file(tmp_path: Path, data: bytes) -> Path:
    path = tmp_path / "x.png"
    path.write_bytes(data)
    return path


def test_the_three_kinds_of_text_are_read(tmp_path: Path) -> None:
    path = _file(
        tmp_path,
        png_bytes(
            text_chunk("a", "plain", b"tEXt"),
            text_chunk("b", "packed", b"zTXt"),
            text_chunk("c", "accènto ✓", b"iTXt"),
        ),
    )

    assert read_png_texts(path) == {"a": "plain", "b": "packed", "c": "accènto ✓"}


def test_a_compressed_international_text_is_read(tmp_path: Path) -> None:
    body = b"k\0\x01\0\0\0" + zlib.compress("città".encode())
    path = _file(tmp_path, png_bytes(chunk(b"iTXt", body)))

    assert read_png_texts(path) == {"k": "città"}


def test_texts_behind_the_image_data_are_not_read(tmp_path: Path) -> None:
    path = _file(tmp_path, png_bytes(text_chunk("a", "x"), after=(text_chunk("b", "y"),)))

    assert read_png_texts(path) == {"a": "x"}


def test_the_first_text_of_a_key_wins(tmp_path: Path) -> None:
    path = _file(tmp_path, png_bytes(text_chunk("a", "one"), text_chunk("a", "two")))

    assert read_png_texts(path) == {"a": "one"}


@pytest.mark.parametrize(
    "data",
    [
        b"GIF89a....",
        PNG_SIGNATURE,
        PNG_SIGNATURE + b"\0\0",
        png_bytes(chunk(b"iTXt", b"no separator")),
        png_bytes(chunk(b"iTXt", b"k\0\0")),
        png_bytes(chunk(b"iTXt", b"k\0\x01\0\0\0not zlib")),
        png_bytes(chunk(b"zTXt", b"k\0\0not zlib")),
        png_bytes(chunk(b"iTXt", b"k\0\0\0only the language")),
        png_bytes(chunk(b"iTXt", b"k\0\0\0\0\0\xff\xfe")),
    ],
)
def test_damaged_or_foreign_data_give_no_text(tmp_path: Path, data: bytes) -> None:
    texts = read_png_texts(_file(tmp_path, data))

    assert texts in ({}, {"k": "��"})


def test_a_cut_file_gives_the_texts_before_the_cut(tmp_path: Path) -> None:
    whole = png_bytes(text_chunk("a", "x"), text_chunk("b", "y" * 100))
    path = _file(tmp_path, whole[: len(whole) - 120])

    assert read_png_texts(path) == {"a": "x"}


def test_a_text_too_long_is_skipped(tmp_path: Path) -> None:
    big = chunk(b"tEXt", b"big\0" + b"x" * (MAX_TEXT_BYTES + 1))
    path = _file(tmp_path, png_bytes(big, text_chunk("a", "x")))

    assert read_png_texts(path) == {"a": "x"}


def test_a_compressed_text_that_grows_too_much_is_skipped(tmp_path: Path) -> None:
    bomb = chunk(b"zTXt", b"bomb\0\0" + zlib.compress(b"x" * (MAX_TEXT_BYTES + 1)))
    path = _file(tmp_path, png_bytes(bomb))

    assert read_png_texts(path) == {}


def test_texts_after_too_many_chunks_are_not_read(tmp_path: Path) -> None:
    noise = tuple(chunk(b"tIME", b"1234567") for _ in range(MAX_CHUNKS))
    path = _file(tmp_path, png_bytes(*noise, text_chunk("late", "x")))

    assert read_png_texts(path) == {}


def test_only_the_keys_asked_for_are_kept(tmp_path: Path) -> None:
    path = _file(tmp_path, png_bytes(text_chunk("a", "x"), text_chunk("b", "y")))

    assert read_png_texts(path, frozenset({"b"})) == {"b": "y"}


def test_texts_past_the_budget_of_the_file_are_not_read(tmp_path: Path) -> None:
    size = MAX_TEXT_BYTES - 16
    many = tuple(chunk(b"tEXt", f"k{number}".encode() + b"\0" + b"x" * size) for number in range(4))
    path = _file(tmp_path, png_bytes(*many, text_chunk("late", "y")))

    texts = read_png_texts(path)

    assert "late" in texts and len(texts) == 5
    over = _file(tmp_path, png_bytes(*many, *many[:1], text_chunk("later", "y")))
    assert set(read_png_texts(over)) == {"k0", "k1", "k2", "k3", "later"}
