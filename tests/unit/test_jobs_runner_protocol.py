"""What the job runner does with the lines a child writes: long, odd, or after the end."""

import json
import time

from anima_merger.core.child_output import LINE_TOO_LONG
from anima_merger.jobs.events import ExitEvent, LineEvent, ProgressEvent, RawLineEvent
from anima_merger.jobs.runner import JobOutcome, run_command
from tests.unit.jobs_helpers import GRACE_S, Recorder, command

SINK_CHILD = (
    "import sys\n"
    "from anima_merger.cli_events import EventSink\n"
    "sink = EventSink(sys.stdout)\n"
    "sink.text('out', 'x' * 5000)\n"
    "sink.text('out', 'after')\n"
    "sink.exit(0)\n"
)


def test_a_5000_character_line_of_the_real_sink_arrives_as_a_cut_line_event() -> None:
    seen = Recorder()

    result = run_command(command(SINK_CHILD), on_event=seen)

    assert result.outcome is JobOutcome.FINISHED
    first = seen.events[0]
    assert isinstance(first, LineEvent)  # valid JSON all the way, not a raw line
    assert first.text.endswith("...") and len(first.text) == 2000
    assert LineEvent(stream="out", text="after") in seen.events
    assert not [e for e in seen.events if isinstance(e, RawLineEvent)]


def test_a_long_valid_json_line_is_still_an_event_when_the_child_did_not_cut_it() -> None:
    code = (
        "import json\n"
        "print(json.dumps({'v': 1, 'type': 'line', 'stream': 'out', 'text': 'z' * 5000}))\n"
    )
    seen = Recorder()

    run_command(command(code), on_event=seen)

    (event,) = seen.events
    assert isinstance(event, LineEvent) and len(event.text) == 2000


def test_a_stdout_line_over_the_protocol_limit_is_a_raw_line_too_long_and_the_next_one_works() -> (
    None
):
    code = "print('y' * 200000)\nprint('next')\n"
    seen = Recorder()

    run_command(command(code), on_event=seen)

    assert seen.events == [
        RawLineEvent(stream="out", text=LINE_TOO_LONG),
        RawLineEvent(stream="out", text="next"),
    ]


def test_a_long_stderr_line_is_cut_and_made_safe() -> None:
    code = "import sys\nprint('\\x1b' + 'e' * 5000, file=sys.stderr)\n"
    seen = Recorder()

    run_command(command(code), on_event=seen)

    (text,) = seen.texts("err")
    assert text.startswith("<U+001B>eee") and text.endswith("...") and len(text) == 2000


def test_odd_characters_in_a_plain_stdout_line_are_shown_as_codes() -> None:
    code = "print('a\\x1b[31m\\u202eb')\n"
    seen = Recorder()

    run_command(command(code), on_event=seen)

    assert seen.texts("out") == ["a<U+001B>[31m<U+202E>b"]


def test_events_after_the_first_exit_event_are_ignored() -> None:
    def event(**fields: object) -> str:
        return json.dumps({"v": 1, **fields})

    code = (
        f"print({event(type='progress', phase='p', done=1, total=2)!r})\n"
        f"print({event(type='exit', code=0)!r})\n"
        f"print({event(type='line', stream='out', text='late')!r})\n"
        f"print({event(type='exit', code=7)!r})\n"
        "print('late raw')\n"
    )
    seen = Recorder()

    result = run_command(command(code), on_event=seen)

    assert seen.events == [ProgressEvent(phase="p", done=1, total=2), ExitEvent(code=0)]
    assert result.outcome is JobOutcome.FINISHED


def test_the_outcome_comes_from_the_exit_code_not_from_the_exit_event() -> None:
    code = "import json, sys\nprint(json.dumps({'v': 1, 'type': 'exit', 'code': 0}))\nsys.exit(4)\n"

    result = run_command(command(code), on_event=Recorder())

    assert (result.outcome, result.exit_code) == (JobOutcome.FAILED, 4)


STOP_FLOOD = (
    "import signal, sys, time\n"
    "def stop(*_):\n"
    "    line = 'x' * 1000\n"
    "    for _ in range(8000):\n"
    "        print(line)\n"
    "    print('last line', flush=True)\n"
    "    sys.exit(130)\n"
    "signal.signal(signal.SIGINT, stop)\n"
    "print('ready', flush=True)\n"
    "time.sleep(60)\n"
)


def test_a_child_that_prints_a_lot_after_sigint_still_stops_quickly_and_keeps_its_last_lines() -> (
    None
):
    seen = Recorder()
    started = time.monotonic()

    result = run_command(
        command(STOP_FLOOD),
        on_event=seen,
        cancel=lambda: "ready" in seen.texts("out"),
        grace_s=20.0,
    )

    assert (result.outcome, result.exit_code) == (JobOutcome.CANCELLED, 130)  # not -15
    assert time.monotonic() - started < 15  # nowhere near the grace of 20 s
    assert seen.texts("out")[-1] == "last line"


def test_a_held_pipe_is_given_up_after_the_drain_budget() -> None:
    code = (
        "import subprocess, sys\n"
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)'],"
        " start_new_session=True)\n"
        "print('left', flush=True)\n"
    )
    started = time.monotonic()

    result = run_command(command(code), on_event=Recorder(), grace_s=GRACE_S, drain_s=0.3)

    assert result.outcome is JobOutcome.FINISHED
    assert time.monotonic() - started < 4
