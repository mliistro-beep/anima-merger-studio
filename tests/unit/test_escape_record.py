"""escape_for_record: a file name made storable in a recipe, deterministically."""

import os

import pytest

from anima_merger.core.escape import escape_for_record


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("plain.safetensors", "plain.safetensors"),
        ("città-é-猫.safetensors", "città-é-猫.safetensors"),
        ("a‮b", "a<U+202E>b"),
        ("a‍b", "a<U+200D>b"),
        ("a\nb", "a<U+000A>b"),
        ("a\x1bb", "a<U+001B>b"),
        ("a\\b", "a<U+005C>b"),
        ("a\U000e0001b", "a<U+E0001>b"),
        (os.fsdecode(b"a\xffb"), "a<0xFF>b"),
        (os.fsdecode(b"\x80\xfe"), "<0x80><0xFE>"),
        ("a\ud800b", "a<U+D800>b"),
    ],
)
def test_what_a_recipe_cannot_hold_is_written_as_a_visible_code(name: str, expected: str) -> None:
    assert escape_for_record(name, limit=255) == expected


def test_the_result_is_always_ascii_safe_to_encode() -> None:
    text = escape_for_record(os.fsdecode(b"\xff\xfe") + "‮", limit=255)
    assert text.encode("utf-8")


def test_a_long_name_keeps_its_start_and_its_end_within_the_limit() -> None:
    name = "S" * 200 + "MIDDLE" + "E" * 200 + ".safetensors"
    short = escape_for_record(name, limit=255)
    assert len(short) == 255
    assert short.startswith("S" * 100) and short.endswith("E.safetensors")
    assert "..." in short and "MIDDLE" not in short
    assert short == escape_for_record(name, limit=255)


def test_the_limit_applies_after_the_escapes() -> None:
    short = escape_for_record("‮" * 100, limit=255)
    assert len(short) == 255


def test_a_name_within_the_limit_is_not_cut() -> None:
    assert escape_for_record("x" * 255, limit=255) == "x" * 255
