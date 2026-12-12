"""The `finding` event (M4.10b4): the CLI tells a reader of `--events` each finding with its code,
and the job queue keeps them in the snapshot of the job, so a page can explain each one."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger.cli import main
from anima_merger.cli_events import MAX_EVENT_TEXT_CHARS, EventSink, use_sink
from anima_merger.cli_op_report import announce
from anima_merger.core.safety_types import Code, Reliability, error, warning
from anima_merger.jobs.events import FindingEvent, RawLineEvent, parse_stdout_line
from anima_merger.jobs.queue import MAX_JOB_FINDINGS, JobQueue
from anima_merger.jobs.spec import JobSpec
from tests.unit.lora_convert_helpers import kohya_lora


def _events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines()]


def _sink() -> tuple[EventSink, io.StringIO]:
    out = io.StringIO()
    return EventSink(out), out


def test_a_finding_event_has_level_code_reliability_and_message() -> None:
    sink, out = _sink()
    sink.finding("warning", "precision_zeroed", "to_verify", "some text")
    assert _events(out.getvalue()) == [
        {
            "v": 1,
            "type": "finding",
            "level": "warning",
            "code": "precision_zeroed",
            "reliability": "to_verify",
            "message": "some text",
        }
    ]


def test_the_same_finding_is_sent_once_and_a_long_message_is_cut() -> None:
    sink, out = _sink()
    sink.finding("warning", "a", "certain", "x" * (MAX_EVENT_TEXT_CHARS + 50))
    sink.finding("warning", "a", "certain", "x" * (MAX_EVENT_TEXT_CHARS + 50))
    sink.finding("warning", "b", "certain", "x" * (MAX_EVENT_TEXT_CHARS + 50))
    sent = _events(out.getvalue())
    assert [event["code"] for event in sent] == ["a", "b"]
    assert len(sent[0]["message"]) == MAX_EVENT_TEXT_CHARS


def test_announce_sends_the_findings_only_when_events_are_on() -> None:
    found = (
        warning(Code.PRECISION_ZEROED, "zeroed"),
        error(Code.SHAPES_DIFFER, "shapes", Reliability.CERTAIN),
        warning(Code.REMAP_SOURCE_ASSUMED, "guess", Reliability.TO_VERIFY),
    )
    announce(found)  # no sink: nothing happens, nothing fails
    sink, out = _sink()
    with use_sink(sink):
        announce(found)
    sent = _events(out.getvalue())
    assert [(e["level"], e["code"], e["reliability"]) for e in sent] == [
        ("warning", "precision_zeroed", "certain"),
        ("error", "shapes_differ", "certain"),
        ("warning", "remap_source_assumed", "to_verify"),
    ]


def test_the_reader_parses_a_finding_and_cleans_its_message() -> None:
    line = json.dumps(
        {
            "v": 1,
            "type": "finding",
            "level": "error",
            "code": "shapes_differ",
            "reliability": "certain",
            "message": "bad\x1b[2Jtext",
        }
    )
    event = parse_stdout_line(line)
    assert isinstance(event, FindingEvent)
    assert (event.level, event.code, event.reliability) == ("error", "shapes_differ", "certain")
    assert "\x1b" not in event.message


@pytest.mark.parametrize(
    "change",
    [{"level": "note"}, {"reliability": "maybe"}, {"code": ""}, {"code": "x" * 200}, {"code": 3}],
)
def test_a_finding_with_a_wrong_field_is_a_raw_line(change: dict[str, object]) -> None:
    fields = {
        "v": 1,
        "type": "finding",
        "level": "warning",
        "code": "a",
        "reliability": "certain",
        "message": "m",
    }
    assert isinstance(parse_stdout_line(json.dumps({**fields, **change})), RawLineEvent)


def _finding(code: str, message: str = "m") -> FindingEvent:
    return FindingEvent(level="warning", code=code, reliability="certain", message=message)


def test_the_queue_keeps_the_findings_of_a_job_once_each_and_bounded() -> None:
    queue = JobQueue()
    job = queue.add(JobSpec("job", ("inspect", "x")))
    queue.start_next()
    queue.apply_event(job.job_id, _finding("a"))
    queue.apply_event(job.job_id, _finding("a"))
    queue.apply_event(job.job_id, _finding("a", "other"))
    assert [(f.code, f.message) for f in queue.get(job.job_id).findings] == [
        ("a", "m"),
        ("a", "other"),
    ]
    for number in range(MAX_JOB_FINDINGS + 5):
        queue.apply_event(job.job_id, _finding(f"c{number}"))
    assert len(queue.get(job.job_id).findings) == MAX_JOB_FINDINGS


def test_a_convert_run_with_events_sends_its_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lora = kohya_lora(tmp_path / "a.safetensors", dtype="F16", alpha=2.0**-6)  # alpha is folded
    out = tmp_path / "b.safetensors"
    code = main(["--events", "convert", str(lora), "--format", "peft", "--out", str(out)])
    assert code == 0
    sent = [e for e in _events(capsys.readouterr().out) if e["type"] == "finding"]
    assert [e["code"] for e in sent] == ["convert_alpha_folded"]
