"""The `error` event (M4.10c2): when a command stops with an error of the app, a reader of
`--events` learns its group, and the queue keeps it, so a page can show the card explaining it."""

import ast
import io
import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli as cli_module
from anima_merger.cli import EXIT_BAD_INPUT, main, print_error
from anima_merger.cli_events import MAX_EVENT_TEXT_CHARS, EventSink, use_sink
from anima_merger.core.arch.errors import NotAnimaModel
from anima_merger.guide.error_groups import GROUPS
from anima_merger.jobs.events import ErrorEvent, RawLineEvent, parse_stdout_line
from anima_merger.jobs.queue import MAX_JOB_ERRORS, JobQueue
from anima_merger.jobs.spec import JobSpec
from anima_merger.viewmodel.merge_form import InvalidMergeForm
from tests.synthetic import write_checkpoint


def _events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines()]


def test_an_error_event_has_the_group_and_the_message_once_and_cut() -> None:
    out = io.StringIO()
    sink = EventSink(out)
    sink.error("not-anima", "x" * (MAX_EVENT_TEXT_CHARS + 9))
    sink.error("not-anima", "x" * (MAX_EVENT_TEXT_CHARS + 9))
    (sent,) = _events(out.getvalue())
    assert (sent["type"], sent["group"]) == ("error", "not-anima")
    assert len(sent["message"]) == MAX_EVENT_TEXT_CHARS


def test_print_error_sends_the_group_of_the_error_it_is_given(
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = io.StringIO()
    with use_sink(EventSink(out)):
        print_error("not anima", error=NotAnimaModel("not anima"))
        print_error("a form value", error=InvalidMergeForm("a form value"))  # no card
        print_error("no error given")
        print_error("an OS error", error=OSError("disk"))
        print_error("no free space", group="writing")
    sent = [e for e in _events(out.getvalue()) if e["type"] == "error"]
    assert [(e["group"], e["message"]) for e in sent] == [
        ("not-anima", "not anima"),
        ("writing", "no free space"),
    ]
    capsys.readouterr()


def test_the_reader_parses_an_error_and_refuses_a_wrong_group() -> None:
    line = {"v": 1, "type": "error", "group": "not-anima", "message": "bad\x1b[2Jtext"}
    event = parse_stdout_line(json.dumps(line))
    assert isinstance(event, ErrorEvent) and event.group == "not-anima"
    assert "\x1b" not in event.message
    for group in ("", "Not Anima", "x" * 100, 3):
        assert isinstance(parse_stdout_line(json.dumps({**line, "group": group})), RawLineEvent)


def _error(group: str, message: str = "m") -> ErrorEvent:
    return ErrorEvent(group=group, message=message)


def test_the_queue_keeps_the_errors_of_a_job_once_each_and_bounded() -> None:
    queue = JobQueue()
    job = queue.add(JobSpec("job", ("inspect", "x")))
    queue.start_next()
    queue.apply_event(job.job_id, _error("not-anima"))
    queue.apply_event(job.job_id, _error("not-anima"))
    assert [e.group for e in queue.get(job.job_id).errors] == ["not-anima"]
    for number in range(MAX_JOB_ERRORS + 5):
        queue.apply_event(job.job_id, _error("weights", f"m{number}"))
    assert len(queue.get(job.job_id).errors) == MAX_JOB_ERRORS


def test_a_command_that_stops_with_an_error_sends_its_group(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    not_a_model = tmp_path / "a.safetensors"
    other = write_checkpoint(tmp_path / "b.safetensors", blocks=28)
    not_a_model.write_bytes(b"not a safetensors file at all")
    code = main(
        [
            "--events",
            "merge",
            "--method=weighted_sum",
            "--preset=flat",
            "--high=0.5",
            f"--out={tmp_path / 'c.safetensors'}",
            str(not_a_model),
            str(other),
        ]
    )
    assert code == EXIT_BAD_INPUT
    sent = [e for e in _events(capsys.readouterr().out) if e["type"] == "error"]
    assert [e["group"] for e in sent] == ["file-format"]


def _print_errors(node: ast.AST) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id == "print_error"
    ]


def _keywords(call: ast.Call) -> dict[str | None, ast.expr]:
    return {k.arg: k.value for k in call.keywords}


def test_every_print_error_in_an_except_gives_the_error() -> None:
    missing = []
    for path in sorted(Path(cli_module.__file__).parent.glob("cli*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for handler in ast.walk(tree):
            if not isinstance(handler, ast.ExceptHandler):
                continue
            for call in _print_errors(ast.Module(body=handler.body, type_ignores=[])):
                if not {"error", "group"} & set(_keywords(call)):
                    missing.append(f"{path.name}:{call.lineno}")  # `except X:` has no name
    assert missing == []


def test_every_group_given_by_name_is_a_group_with_a_card() -> None:
    given = {
        _keywords(call)["group"].value  # type: ignore[attr-defined]
        for path in Path(cli_module.__file__).parent.glob("cli*.py")
        for call in _print_errors(ast.parse(path.read_text(encoding="utf-8")))
        if "group" in _keywords(call)
    }
    assert given and given <= set(GROUPS)
