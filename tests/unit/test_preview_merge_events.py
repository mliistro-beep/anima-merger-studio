"""The MERGE line of the generation script: read by the app and shown like the steps."""

import io

import pytest

from anima_merger.cli_generate_report import Reporter
from anima_merger.preview.run_process import MergeStep, Step, parse_line


class FakeTerminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_a_merge_line_is_a_count_of_tensors() -> None:
    assert parse_line("MERGE: 3/10") == MergeStep(3, 10)


@pytest.mark.parametrize("line", ["MERGE: x/10", "MERGE: 3", "MERGE: -1/4", "MERGE: 3/"])
def test_a_merge_line_that_is_not_a_count_is_not_an_event(line: str) -> None:
    assert parse_line(line) is None


def test_merge_progress_is_not_shown_off_a_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    reporter = Reporter()

    reporter(MergeStep(1, 9))
    reporter.finish()

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_merge_progress_is_shown_in_place_and_cleared_before_the_steps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = FakeTerminal()
    monkeypatch.setattr("sys.stderr", terminal)
    monkeypatch.setattr("sys.stdout", io.StringIO())
    reporter = Reporter()

    reporter(MergeStep(9, 9))
    reporter(Step(1, 30))
    reporter(Step(2, 30))
    reporter.finish()

    assert terminal.getvalue() == "\rmerge 9/9\r\x1b[K\rstep 1/30\rstep 2/30\r\x1b[K"
