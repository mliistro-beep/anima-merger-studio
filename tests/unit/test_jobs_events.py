"""The parser of the events a child `anima-merger --events` writes."""

import json

import pytest

from anima_merger.jobs.events import (
    ExitEvent,
    LineEvent,
    ProgressEvent,
    RawLineEvent,
    parse_stdout_line,
    stderr_line,
)


def _dumps(**fields: object) -> str:
    return json.dumps({"v": 1, **fields}, ensure_ascii=False)


def test_a_line_event_is_parsed() -> None:
    event = parse_stdout_line(_dumps(type="line", stream="err", text="caffè 日本"))

    assert event == LineEvent(stream="err", text="caffè 日本")


def test_a_progress_event_is_parsed_with_its_unit() -> None:
    event = parse_stdout_line(_dumps(type="progress", phase="map", done=1, total=4, unit="bytes"))

    assert event == ProgressEvent(phase="map", done=1, total=4, unit="bytes")


def test_a_progress_event_without_a_phase_or_unit_uses_the_defaults() -> None:
    event = parse_stdout_line(_dumps(type="progress", phase=None, done=0, total=0))

    assert event == ProgressEvent(phase=None, done=0, total=0, unit="items")


def test_an_exit_event_is_parsed() -> None:
    assert parse_stdout_line(_dumps(type="exit", code=130)) == ExitEvent(code=130)


def test_unknown_fields_are_ignored_so_a_newer_child_still_parses() -> None:
    event = parse_stdout_line(_dumps(type="exit", code=0, extra="later"))

    assert event == ExitEvent(code=0)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "plain text",
        "Traceback (most recent call last):",
        "{not json",
        "[1, 2]",
        '"a string"',
        "123",
        "null",
        '{"v": 1}',
        _dumps(type="mystery"),
        json.dumps({"type": "exit", "code": 0}),  # no version
        json.dumps({"v": 2, "type": "exit", "code": 0}),  # another version
        _dumps(type="exit", code="0"),  # wrong type
        _dumps(type="exit", code=True),  # a bool is not an exit code
        _dumps(type="exit"),  # missing field
        _dumps(type="line", stream="both", text="x"),
        _dumps(type="line", stream="out", text=5),
        _dumps(type="progress", phase="p", done=-1, total=2),
        _dumps(type="progress", phase="p", done=1, total=2, unit="parsecs"),
        _dumps(type="progress", phase=3, done=1, total=2),
        "[" * 100000,  # nesting too deep for the JSON parser
    ],
)
def test_anything_else_is_a_raw_stdout_line_never_an_exception(text: str) -> None:
    assert parse_stdout_line(text) == RawLineEvent(stream="out", text=text)


def test_a_line_of_stderr_is_a_raw_err_line_even_when_it_looks_like_an_event() -> None:
    text = _dumps(type="exit", code=0)

    assert stderr_line(text) == RawLineEvent(stream="err", text=text)


def test_events_are_immutable() -> None:
    event = ExitEvent(code=0)

    with pytest.raises(Exception, match="frozen"):
        event.code = 1  # type: ignore[misc]


@pytest.mark.parametrize("encode_ascii", [True, False])
def test_controls_and_invisible_characters_in_a_line_event_are_shown_as_codes(
    encode_ascii: bool,
) -> None:
    text = "a\u001bb‮c d\u0000e​f\tg"
    raw = json.dumps(
        {"v": 1, "type": "line", "stream": "out", "text": text}, ensure_ascii=encode_ascii
    )

    event = parse_stdout_line(raw)

    assert event == LineEvent(
        stream="out", text="a<U+001B>b<U+202E>c<U+2028>d<U+0000>e<U+200B>f\tg"
    )


def test_a_phase_with_controls_is_made_safe() -> None:
    event = parse_stdout_line(_dumps(type="progress", phase="x\u001b[2Jy‮", done=1, total=2))

    assert isinstance(event, ProgressEvent)
    assert event.phase == "x<U+001B>[2Jy<U+202E>"


def test_a_raw_line_is_made_safe_and_bounded() -> None:
    event = parse_stdout_line("boom \u001b[31m‮ " + "z" * 5000)

    assert isinstance(event, RawLineEvent)
    assert "\u001b" not in event.text and "‮" not in event.text
    assert event.text.startswith("boom <U+001B>[31m<U+202E> ")
    assert len(event.text) == 2000
    assert event.text.endswith("...")


def test_a_long_text_in_a_line_event_is_bounded() -> None:
    event = parse_stdout_line(_dumps(type="line", stream="out", text="q" * 9000))

    assert isinstance(event, LineEvent)
    assert len(event.text) == 2000
    assert event.text.endswith("...")


def test_stderr_lines_are_made_safe_too() -> None:
    assert stderr_line("bad ‮").text == "bad <U+202E>"
