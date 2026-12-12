"""The `--events` mode of the command line: one JSON event per line on stdout."""

import io
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from anima_merger import __version__, cli_run
from anima_merger import cli as cli_module
from anima_merger.cli import (
    build_parsers,
    clear_progress,
    main,
    print_error,
    print_lines,
    progress_for,
    write_text,
)
from anima_merger.cli_events import (
    MAX_EVENT_TEXT_CHARS,
    MAX_PHASE_CHARS,
    EventSink,
    active_sink,
    use_sink,
    wants_events,
)
from tests.synthetic import write_checkpoint
from tests.unit.cli_helpers import ClosedPipe


class FakeClock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class FakeTimer:
    """Stands for threading.Timer: nothing runs until the test calls `fire`."""

    created: "list[FakeTimer]"

    def __init__(self, interval: float, function: Callable[[], None]) -> None:
        self.interval = interval
        self.function = function
        self.daemon = False
        self.started = False
        self.cancelled = False
        FakeTimer.created.append(self)

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        self.function()


@pytest.fixture(autouse=True)
def _fresh_timers() -> None:
    FakeTimer.created = []


def _events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines()]


def _sink(clock: FakeClock | None = None) -> tuple[EventSink, io.StringIO]:
    out = io.StringIO()
    return EventSink(out, clock=clock or FakeClock(), timer_factory=FakeTimer), out


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, list[dict[str, Any]]]:
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    assert captured.err == ""  # in events mode everything goes through stdout
    return code, _events(captured.out)


# --- wants_events ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--events", "inspect", "x"], True),
        (["--version", "--events"], True),
        (["inspect", "--events"], False),  # after the command it is not the global option
        (["inspect", "x"], False),
        ([], False),
    ],
)
def test_events_is_a_global_option_before_the_command(argv: list[str], expected: bool) -> None:
    assert wants_events(argv) is expected


# --- the sink -------------------------------------------------------------------------------


def test_a_line_event_has_version_type_stream_and_text() -> None:
    sink, out = _sink()

    sink.text("err", "caffè 日本\n")

    assert out.getvalue() == ('{"v":1,"type":"line","stream":"err","text":"caffè 日本"}\n')


def test_text_with_several_lines_becomes_one_event_per_line() -> None:
    sink, out = _sink()

    sink.text("out", "a\n\nb\n\n")

    assert [e["text"] for e in _events(out.getvalue())] == ["a", "", "b", ""]


def test_text_without_a_final_newline_is_one_line() -> None:
    sink, out = _sink()

    sink.text("out", "abc")

    assert [e["text"] for e in _events(out.getvalue())] == ["abc"]


def test_an_empty_parser_message_emits_nothing() -> None:
    from anima_merger.cli_parsers import SafeArgumentParser

    sink, out = _sink()

    with use_sink(sink):
        SafeArgumentParser()._print_message("")

    assert out.getvalue() == ""


def test_empty_text_emits_nothing() -> None:
    sink, out = _sink()

    sink.text("out", "")

    assert out.getvalue() == ""


def test_carriage_returns_and_quotes_are_escaped_in_json() -> None:
    sink, out = _sink()

    sink.text("out", 'a\r"b"\n')

    assert out.getvalue().count("\n") == 1
    assert _events(out.getvalue())[0]["text"] == 'a\r"b"'


def test_the_first_progress_is_emitted_and_the_fast_ones_after_it_are_throttled() -> None:
    clock = FakeClock()
    sink, out = _sink(clock)

    sink.progress("map", 1, 10)
    clock.now += 0.01
    sink.progress("map", 2, 10)
    clock.now += 0.01
    sink.progress("map", 3, 10)

    events = _events(out.getvalue())
    assert [(e["done"], e["total"]) for e in events] == [(1, 10)]
    assert events[0] == {
        "v": 1,
        "type": "progress",
        "phase": "map",
        "done": 1,
        "total": 10,
        "unit": "items",
    }


def test_progress_after_the_interval_is_emitted() -> None:
    clock = FakeClock()
    sink, out = _sink(clock)

    sink.progress(None, 1, 10)
    clock.now += 0.11
    sink.progress(None, 2, 10)

    events = _events(out.getvalue())
    assert [e["done"] for e in events] == [1, 2]
    assert events[0]["phase"] is None


def test_the_last_progress_is_always_emitted() -> None:
    clock = FakeClock()
    sink, out = _sink(clock)

    sink.progress("p", 1, 3)
    sink.progress("p", 3, 3)

    assert [e["done"] for e in _events(out.getvalue())] == [1, 3]


def test_a_held_back_progress_is_flushed_on_request_once() -> None:
    sink, out = _sink()
    sink.progress("p", 1, 10)
    sink.progress("p", 2, 10)

    sink.flush_progress()
    sink.flush_progress()

    assert [e["done"] for e in _events(out.getvalue())] == [1, 2]


def test_a_new_phase_does_not_lose_the_held_back_progress_of_the_old_one() -> None:
    sink, out = _sink()
    sink.progress("a", 1, 10)
    sink.progress("a", 5, 10)

    sink.progress("b", 1, 4)

    seen = [(e["phase"], e["done"]) for e in _events(out.getvalue())]
    assert seen == [("a", 1), ("a", 5), ("b", 1)]


def test_a_line_keeps_its_place_after_the_held_back_progress() -> None:
    sink, out = _sink()
    sink.progress("p", 1, 10)
    sink.progress("p", 2, 10)

    sink.text("out", "hello\n")

    kinds = [e["type"] for e in _events(out.getvalue())]
    assert kinds == ["progress", "progress", "line"]


def test_exit_flushes_the_held_progress_and_is_the_last_event() -> None:
    sink, out = _sink()
    sink.progress("p", 1, 10)
    sink.progress("p", 2, 10)

    sink.exit(3)

    events = _events(out.getvalue())
    assert [e["type"] for e in events] == ["progress", "progress", "exit"]
    assert events[-1] == {"v": 1, "type": "exit", "code": 3}


def test_exit_survives_a_closed_pipe() -> None:
    sink = EventSink(ClosedPipe(fail_on_write=True))  # type: ignore[arg-type]

    sink.exit(141)  # must not raise


def test_use_sink_sets_and_clears_the_active_sink() -> None:
    sink, _ = _sink()
    assert active_sink() is None

    with use_sink(sink):
        assert active_sink() is sink

    assert active_sink() is None


# --- the central helpers ---------------------------------------------------------------------


def test_print_lines_and_print_error_become_line_events() -> None:
    sink, out = _sink()

    with use_sink(sink):
        print_lines(["one", "two"])
        print_lines(["warn"], stderr=True)
        print_error("bad thing")

    assert [(e["stream"], e["text"]) for e in _events(out.getvalue())] == [
        ("out", "one"),
        ("out", "two"),
        ("err", "warn"),
        ("err", "anima-merger: error: bad thing"),
    ]


def test_progress_for_emits_without_a_terminal_and_without_clearing() -> None:
    sink, out = _sink()
    stream = io.StringIO()  # not a terminal

    with use_sink(sink):
        show = progress_for(stream, "map")
        assert show is not None
        show(1, 2)
        clear_progress(stream)

    assert stream.getvalue() == ""
    assert [e["done"] for e in _events(out.getvalue())] == [1]


def test_byte_progress_emits_bytes_with_the_bare_phase_name() -> None:
    sink, out = _sink()

    with use_sink(sink):
        show = cli_run.byte_progress(io.StringIO(), "convert")
        assert show is not None
        show(5_000_000, 10_000_000)

    event = _events(out.getvalue())[0]
    assert (event["phase"], event["done"], event["total"], event["unit"]) == (
        "convert",
        5_000_000,
        10_000_000,
        "bytes",
    )


def test_clear_progress_flushes_the_held_event() -> None:
    sink, out = _sink()
    with use_sink(sink):
        show = progress_for(io.StringIO(), "p")
        assert show is not None
        show(1, 10)
        show(2, 10)
        clear_progress(io.StringIO())

    assert [e["done"] for e in _events(out.getvalue())] == [1, 2]


def test_without_events_progress_is_none_off_a_terminal() -> None:
    assert progress_for(io.StringIO(), "p") is None
    assert cli_run.byte_progress(io.StringIO(), "p") is None


# --- main ------------------------------------------------------------------------------------


def test_main_inspect_prints_events_and_ends_with_exit_0(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    model = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    code, events = _run(capsys, "--events", "inspect", model)

    assert code == 0
    assert all(e["v"] == 1 for e in events)
    assert events[-1] == {"v": 1, "type": "exit", "code": 0}
    assert [e["type"] for e in events].count("exit") == 1
    assert any(e["type"] == "line" and e["stream"] == "out" for e in events)


def test_main_events_output_carries_the_same_text_as_the_plain_output(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    model = write_checkpoint(tmp_path / "m.safetensors", blocks=28)
    main(["inspect", str(model)])
    plain = capsys.readouterr().out

    _, events = _run(capsys, "--events", "inspect", model)

    text = "\n".join(e["text"] for e in events if e["type"] == "line" and e["stream"] == "out")
    assert text.rstrip("\n") == plain.rstrip("\n")


def test_main_error_is_a_line_on_err_then_exit_1(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    code, events = _run(capsys, "--events", "inspect", tmp_path / "missing.safetensors")

    assert code == 1
    errors = [e["text"] for e in events if e["type"] == "line" and e["stream"] == "err"]
    assert errors and errors[0].startswith("anima-merger: error:")
    assert events[-1] == {"v": 1, "type": "exit", "code": 1}


def test_main_usage_error_is_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    code, events = _run(capsys, "--events", "inspect")

    assert code == 2
    assert any(
        e["type"] == "line" and e["stream"] == "err" and "usage" in e["text"] for e in events
    )
    assert events[-1] == {"v": 1, "type": "exit", "code": 2}


def test_main_without_a_command_prints_help_as_events_and_exit_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, events = _run(capsys, "--events")

    assert code == 2
    assert any("COMMAND" in e.get("text", "") for e in events)
    assert events[-1]["code"] == 2


def test_main_help_and_version_are_events_with_exit_0(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, events = _run(capsys, "--events", "--version")
    assert code == 0
    assert events[0] == {
        "v": 1,
        "type": "line",
        "stream": "out",
        "text": f"anima-merger {__version__}",
    }
    assert events[-1] == {"v": 1, "type": "exit", "code": 0}

    code, events = _run(capsys, "--events", "inspect", "--help")
    assert code == 0
    assert any("--csv" in e.get("text", "") for e in events)
    assert events[-1]["code"] == 0


def test_main_cancel_is_exit_130(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    def interrupted(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "inspect_paths", interrupted)

    code, events = _run(capsys, "--events", "inspect", model)

    assert code == 130
    assert events[-1] == {"v": 1, "type": "exit", "code": 130}
    assert any("cancelled" in e.get("text", "") for e in events)


def test_main_closed_pipe_still_tries_the_exit_event(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model = write_checkpoint(tmp_path / "m.safetensors", blocks=28)
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=True))
    monkeypatch.setattr(cli_module, "_discard_stdout", lambda: None)

    code = main(["--events", "inspect", str(model)])

    assert code == 141


def test_main_unexpected_exception_still_emits_exit_1(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_argv: object) -> int:
        raise RuntimeError("bug")

    monkeypatch.setattr(cli_module, "_main", boom)

    with pytest.raises(RuntimeError):
        main(["--events", "inspect", "x"])

    assert _events(capsys.readouterr().out)[-1] == {"v": 1, "type": "exit", "code": 1}
    assert active_sink() is None


def test_main_uncaught_interrupt_emits_exit_130(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(_argv: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "_main", interrupted)

    with pytest.raises(KeyboardInterrupt):
        main(["--events", "inspect", "x"])

    assert _events(capsys.readouterr().out)[-1]["code"] == 130


def test_without_events_the_output_is_plain_text(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    model = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    code = main(["inspect", str(model)])
    out = capsys.readouterr().out

    assert code == 0
    assert not out.startswith("{")
    assert '"type"' not in out


# --- review fixes -----------------------------------------------------------------------------


def test_a_long_text_is_cut_before_it_is_encoded_and_marked_as_cut() -> None:
    sink, out = _sink()

    sink.text("out", "x" * 5000 + "\n")

    text = _events(out.getvalue())[0]["text"]
    assert len(text) == MAX_EVENT_TEXT_CHARS
    assert text.endswith("...")


def test_a_text_of_the_limit_length_is_not_cut() -> None:
    sink, out = _sink()

    sink.text("out", "y" * MAX_EVENT_TEXT_CHARS)

    assert _events(out.getvalue())[0]["text"] == "y" * MAX_EVENT_TEXT_CHARS


def test_a_long_phase_is_cut_too() -> None:
    sink, out = _sink()

    sink.progress("p" * 1000, 1, 1)

    phase = _events(out.getvalue())[0]["phase"]
    assert len(phase) == MAX_PHASE_CHARS
    assert phase.endswith("...")


def test_a_held_back_progress_is_flushed_by_the_timer_when_nothing_follows() -> None:
    clock = FakeClock()
    sink, out = _sink(clock)
    sink.progress("map", 1, 10)
    clock.now += 0.04

    sink.progress("map", 2, 10)  # held back

    assert len(_events(out.getvalue())) == 1
    (timer,) = FakeTimer.created
    assert timer.started
    assert timer.interval == pytest.approx(0.06)
    timer.fire()
    assert [e["done"] for e in _events(out.getvalue())] == [1, 2]


def test_a_second_firing_or_a_flush_before_it_writes_nothing_twice() -> None:
    clock = FakeClock()
    sink, out = _sink(clock)
    sink.progress("map", 1, 10)
    sink.progress("map", 2, 10)
    (timer,) = FakeTimer.created

    sink.flush_progress()
    timer.fire()
    timer.fire()

    assert [e["done"] for e in _events(out.getvalue())] == [1, 2]
    assert timer.cancelled


def test_the_timer_does_not_write_after_exit() -> None:
    sink, out = _sink()
    sink.progress("map", 1, 10)
    sink.progress("map", 2, 10)
    (timer,) = FakeTimer.created
    sink.exit(0)
    written = out.getvalue()

    timer.fire()

    assert out.getvalue() == written
    assert timer.cancelled


def test_the_timer_survives_a_closed_pipe() -> None:
    clock = FakeClock()
    out = io.StringIO()
    sink = EventSink(out, clock=clock, timer_factory=FakeTimer)
    sink.progress("map", 1, 10)
    sink.progress("map", 2, 10)
    out.close()

    FakeTimer.created[0].fire()  # must not raise: nobody is left to tell


def test_the_real_timer_flushes_a_held_progress_without_another_event() -> None:
    out = io.StringIO()
    sink = EventSink(out, min_interval_s=0.05)
    sink.progress("map", 1, 10)
    sink.progress("map", 2, 10)

    end = time.monotonic() + 10
    while len(out.getvalue().splitlines()) < 2 and time.monotonic() < end:
        time.sleep(0.02)

    assert [e["done"] for e in _events(out.getvalue())] == [1, 2]
    sink.exit(0)


@pytest.mark.parametrize(
    "argv", [["--version"], ["--help"], ["inspect", "--help"], ["merge", "-h"]]
)
def test_help_and_version_are_line_events_with_the_text_of_the_plain_run(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    assert main(argv) == 0
    plain = capsys.readouterr().out

    code, events = _run(capsys, "--events", *argv)

    lines = [e for e in events if e["type"] == "line"]
    assert code == 0
    assert {e["stream"] for e in lines} == {"out"}
    assert "\n".join(e["text"] for e in lines) == plain.rstrip("\n")


@pytest.mark.parametrize(
    ("emit", "expected_out", "expected_err"),
    [
        (lambda: print_lines(["a", "b"]), "a\nb\n", ""),
        (lambda: print_lines(["a"], stderr=True), "", "a\n"),
        (lambda: print_lines([]), "", ""),
        (lambda: print_error("bad"), "", "anima-merger: error: bad\n"),
        (lambda: write_text("t", end=""), "t", ""),
        (lambda: write_text("t", end="\n\n"), "t\n\n", ""),
        (lambda: write_text("t", stderr=True), "", "t\n"),
        (lambda: write_text("t", stderr=True, end=""), "", "t"),
    ],
)
def test_without_events_the_printers_write_exactly_the_old_plain_text(
    capsys: pytest.CaptureFixture[str],
    emit: Callable[[], None],
    expected_out: str,
    expected_err: str,
) -> None:
    emit()

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == (expected_out, expected_err)


def test_without_events_version_and_help_are_the_plain_argparse_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out == f"anima-merger {__version__}\n"

    assert main(["--help"]) == 0
    assert capsys.readouterr().out == build_parsers()[0].format_help()
