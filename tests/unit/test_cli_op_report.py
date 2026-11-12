"""The report helpers shared by `lora-merge`, `lora-resize` and `extract`."""

from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_op_report
from anima_merger.cli_op_report import check_disk_space, report_findings, write_table
from anima_merger.core.safe_write import SafeWriteError
from anima_merger.core.safety_types import Code, SafetyReport, error, warning


def report() -> SafetyReport:
    return SafetyReport(
        (
            warning(Code.EXTRACT_MIXED_TYPES, "mixed types"),
            warning(Code.EXTRACT_UNMATCHED_TENSORS, "odd tensors"),
            error(Code.EXTRACT_SAME_FILE, "same file"),
        )
    )


def test_warnings_go_to_the_output_with_their_label_and_errors_to_the_error_stream(
    capsys: pytest.CaptureFixture[str],
) -> None:
    shown = report_findings(report())
    captured = capsys.readouterr()
    assert shown == ["mixed types", "odd tensors"]
    assert captured.out.splitlines()[0].startswith("warning: mixed types (reliability: ")
    assert len(captured.out.splitlines()) == 2
    assert "error: same file (reliability: " in captured.err


def test_what_was_shown_before_is_not_printed_again_and_is_returned(
    capsys: pytest.CaptureFixture[str],
) -> None:
    shown = report_findings(report(), already=["mixed types"])
    out = capsys.readouterr().out
    assert "mixed types" not in out and "odd tensors" in out
    assert shown == ["mixed types", "odd tensors"]


def test_extra_texts_are_printed_once_after_the_findings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    shown = report_findings(report(), extra=["odd tensors", "a note", "mixed types"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[2:] == ["warning: a note"] and len(lines) == 3
    assert shown == ["mixed types", "odd tensors", "a note"]
    shown = report_findings(SafetyReport(()), already=["a note"], extra=["a note", "b"])
    assert shown == ["a note", "b"]
    assert capsys.readouterr().out == "warning: b\n"


def test_enough_space_gives_the_line_and_no_problem(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_op_report, "free_space", lambda folder: (1, 5_000))
    line, problems = check_disk_space("merged LoRA", 1_000, tmp_path / "o.safetensors", exact=True)
    assert line == (f"Disk space: the merged LoRA needs about 1.0 KB; 5.0 KB free in {tmp_path}")
    assert problems == []


def test_too_little_space_is_a_problem_that_says_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_op_report, "free_space", lambda folder: (1, 10))
    line, problems = check_disk_space("LoRA", 1_000, tmp_path / "o.safetensors", exact=False)
    assert "needs at most about 1.0 KB" in line
    assert problems == [
        f"not enough free disk space in {tmp_path} for the LoRA. Free some space or choose "
        "another folder"
    ]


def test_no_csv_asked_writes_nothing_and_is_ok() -> None:
    def writer(*args: Any) -> Path:
        pytest.fail("a CSV was written")

    assert write_table(writer, ("a",), [["1"]], None, lora=None, advice="x") == 0


def test_a_csv_is_written_and_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    done = tmp_path / "t.csv"

    def writer(columns: tuple[str, ...], rows: list[list[str]], dest: Path) -> Path:
        dest.write_text(",".join(columns) + "\n" + rows[0][0], encoding="utf-8")
        return dest

    assert write_table(writer, ("a",), [["1"]], done, lora=None, advice="x") == 0
    assert capsys.readouterr().out.startswith(f"CSV written: {done} (")


@pytest.mark.parametrize("lora", [None, Path("/out/x.safetensors")])
def test_a_failed_csv_is_exit_1_and_says_whether_the_lora_is_kept(
    lora: Path | None, capsys: pytest.CaptureFixture[str]
) -> None:
    def failing(*args: Any) -> Path:
        raise SafeWriteError("disk went away")

    code = write_table(failing, ("a",), [["1"]], Path("t.csv"), lora=lora, advice="Do this")
    err = capsys.readouterr().err
    assert code == 1 and "the CSV was not written: disk went away." in err
    assert err.rstrip().endswith("Do this")
    kept = "The LoRA is kept and not touched (/out/x.safetensors)."
    assert (kept in err) == (lora is not None)


def test_an_os_error_is_told_in_plain_words(capsys: pytest.CaptureFixture[str]) -> None:
    def failing(*args: Any) -> Path:
        raise OSError(28, "No space left on device")

    assert write_table(failing, ("a",), [], Path("t.csv"), lora=None, advice="x") == 1
    assert "No space left" in capsys.readouterr().err
