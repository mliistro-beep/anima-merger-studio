"""read_setting: one metadata value read as untrusted text, a strict number or a number-or-None."""

import pytest

from anima_merger.core.lora_setting import (
    MAX_SETTING_CHARS,
    NOT_READABLE,
    read_setting,
    read_settings,
)


def value(text: str, kind: str) -> str | None:
    setting = read_setting({"k": text}, "k", kind)  # type: ignore[arg-type]
    assert setting is not None and setting.key == "k"
    return setting.value


def test_a_missing_key_gives_none() -> None:
    assert read_setting({"other": "1"}, "k", "int") is None


def test_the_not_readable_text_is_the_one_users_see() -> None:
    assert NOT_READABLE == "not readable"


@pytest.mark.parametrize(
    ("text", "expected"),
    [("AdamW8bit", "AdamW8bit"), ("cosine with restarts", "cosine with restarts"), ("", "")],
)
def test_plain_text_is_kept_as_it_is(text: str, expected: str) -> None:
    assert value(text, "text") == expected


@pytest.mark.parametrize(
    "text",
    [
        "a\nb",
        "bell\x07",
        "evil‮gnp.exe",  # right-to-left override (bidi)
        "zero​width",
        "lone\ud800surrogate",
        "privateuse",
        "x" * (MAX_SETTING_CHARS + 1),
    ],
)
def test_text_with_control_or_invisible_characters_or_too_long_is_not_readable(text: str) -> None:
    assert value(text, "text") is None


def test_text_of_the_exact_limit_is_kept() -> None:
    assert value("y" * MAX_SETTING_CHARS, "text") == "y" * MAX_SETTING_CHARS


@pytest.mark.parametrize(
    ("text", "expected"),
    [("0", "0"), ("42", "42"), ("007", "7"), ("999999999999999", "999999999999999")],
)
def test_whole_numbers_are_parsed_strictly(text: str, expected: str) -> None:
    assert value(text, "int") == expected


@pytest.mark.parametrize(
    "text",
    ["", "-1", "+1", "1.5", "1e3", " 1", "1 ", "1_0", "١٢", "0x10", "abc", "None", "9" * 16, "nan"],
)
def test_whole_numbers_that_are_not_plain_are_not_readable(text: str) -> None:
    assert value(text, "int") is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1e-4", "0.0001"),
        ("0.5", "0.5"),
        ("-0.5", "-0.5"),
        ("5e-05", "5e-05"),
        ("3", "3"),
        ("1E3", "1000"),
    ],
)
def test_decimals_are_parsed_strictly_and_written_in_a_short_form(text: str, expected: str) -> None:
    assert value(text, "float") == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "inf",
        "-inf",
        "nan",
        "1e999",
        "1e-999x",
        "1_0.5",
        " 1.5",
        "1,5",
        "١.5",
        ".5",
        "1.",
        "1" * 33,
        "--1",
    ],
)
def test_decimals_that_are_not_plain_or_not_finite_are_not_readable(text: str) -> None:
    assert value(text, "float") is None


def test_none_is_accepted_only_by_the_or_none_kinds() -> None:
    assert value("None", "int_or_none") == "None"
    assert value("None", "float_or_none") == "None"
    assert value("None", "int") is None
    assert value("None", "float") is None
    assert value("none", "float_or_none") is None
    assert value("7", "int_or_none") == "7"
    assert value("0.25", "float_or_none") == "0.25"
    assert value("x", "float_or_none") is None


def test_read_settings_keeps_the_order_of_the_table_and_skips_missing_keys() -> None:
    metadata = {"b": "2", "a": "x", "z": "9"}
    got = read_settings(metadata, (("a", "text"), ("missing", "int"), ("b", "int")))
    assert [(s.key, s.value) for s in got] == [("a", "x"), ("b", "2")]


def test_a_setting_says_whether_it_is_readable() -> None:
    assert read_setting({"k": "1"}, "k", "int") is not None
    got = read_settings({"a": "1", "b": "x"}, (("a", "int"), ("b", "int")))
    assert [s.readable for s in got] == [True, False]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("None", "None"),
        ("1e-4", "0.0001"),
        ("[1.0, 1.0]", "[1, 1]"),
        ("[0.0001,5e-05]", "[0.0001, 5e-05]"),
        ("[2]", "[2]"),
        ("[ 1.5 , 2.5 ]", "[1.5, 2.5]"),
    ],
)
def test_a_number_or_a_short_list_of_numbers_is_read_by_the_list_kind(
    text: str, expected: str
) -> None:
    assert value(text, "float_list_or_none") == expected


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "[1.0,",
        "[1.0 1.0]",
        "[a, b]",
        "[nan]",
        "[1e999]",
        "[" + "1," * 9 + "1]",
        "(1.0, 1.0)",
        "[1.0]x",
    ],
)
def test_a_list_that_is_not_plain_numbers_is_not_readable(text: str) -> None:
    assert value(text, "float_list_or_none") is None


def display(text: str) -> tuple[str | None, bool]:
    setting = read_setting({"k": text}, "k", "display")
    assert setting is not None
    return setting.value, setting.shortened


def test_display_text_is_kept_when_it_is_plain_and_short() -> None:
    assert display("Anima LoRA - 2026-10-20") == ("Anima LoRA - 2026-10-20", False)
    assert display("") == ("", False)


def test_display_text_is_shown_escaped_not_refused() -> None:
    assert display("line one\nline two") == ("line one<U+000A>line two", False)
    assert display("esc\x1b[31mred") == ("esc<U+001B>[31mred", False)
    assert display("evil‮gnp") == ("evil<U+202E>gnp", False)
    assert display("back\\slash") == ("back<U+005C>slash", False)


def test_a_long_display_text_is_shortened_and_marked() -> None:
    value, shortened = display("a" * 1000 + "\n" + "b" * 1000)
    assert shortened is True
    assert value is not None and len(value) == MAX_SETTING_CHARS and "..." in value
    assert value.startswith("aaa") and value.endswith("bbb")


def test_a_display_text_of_the_exact_limit_is_not_marked() -> None:
    value, shortened = display("y" * MAX_SETTING_CHARS)
    assert (value, shortened) == ("y" * MAX_SETTING_CHARS, False)


def test_a_huge_display_text_is_cut_before_it_is_scanned() -> None:
    value, shortened = display("z" * 5_000_000)
    assert shortened is True and value is not None and len(value) == MAX_SETTING_CHARS


def test_a_text_that_is_long_only_once_escaped_is_shortened() -> None:
    value, shortened = display("\n" * 100)  # 100 characters, 800 once escaped
    assert shortened is True and value is not None and len(value) == MAX_SETTING_CHARS


def test_the_strict_text_kind_still_refuses_what_display_shows() -> None:
    assert value("a\nb", "text") is None
