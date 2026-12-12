"""The `history` command: list, search and show the operations the app ran."""

from datetime import datetime
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.history.journal import append_entry, remove_entry
from tests.unit.history_helpers import entry


@pytest.fixture
def journal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(folder))
    return folder / "history.jsonl"


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["history", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def local(number: int) -> str:
    return entry(number).started.astimezone().strftime("%Y-%m-%d %H:%M")


def test_an_empty_history_says_what_it_will_hold(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(capsys)
    assert (code, err) == (0, "")
    assert "The History is empty" in out
    assert "recorded when they end" in out
    assert not journal.exists()  # showing never creates the file


def test_the_list_shows_the_newest_first_with_id_time_outcome_and_file(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1))
    append_entry(journal, entry(2, outcome="failed", exit_code=1, error="no room", outputs=()))
    code, out, _ = run(capsys, "list")
    assert code == 0
    lines = out.splitlines()
    assert "2 entries, newest first" in lines[0]
    second, first = lines[1], lines[2]
    assert second.startswith(entry(2).id[:8]) and "failed" in second and "no room" in second
    assert local(2) in second
    assert first.startswith(entry(1).id[:8]) and "finished" in first
    assert "out.safetensors" in first and "12.5 s" in first


def test_without_an_action_the_list_is_shown(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1))
    assert entry(1).id[:8] in run(capsys)[1]


def test_more_files_written_are_counted_on_the_line(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outputs = tuple({"path": Path(f"/g/cell_{n}.png"), "size": 1} for n in range(3))
    append_entry(journal, entry(1, outputs=outputs, outputs_dropped=2))
    assert "cell_0.png (+4 more)" in run(capsys, "list")[1]


def test_the_limit_and_the_filters_narrow_the_list(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for number in range(1, 6):
        append_entry(journal, entry(number))
    append_entry(journal, entry(6, command="grid", args=("grid",), outcome="cancelled"))
    out = run(capsys, "list", "--limit", "2")[1]
    assert "2 of 6 entries" in out and entry(6).id[:8] in out and entry(4).id[:8] not in out
    out = run(capsys, "list", "--command", "grid")[1]
    assert "1 of 6 entries" in out
    out = run(capsys, "list", "--outcome", "finished", "--limit", "0")[1]
    assert "5 of 6 entries" in out


def test_search_finds_a_text_in_paths(journal: Path, capsys: pytest.CaptureFixture[str]) -> None:
    append_entry(journal, entry(1))
    append_entry(journal, entry(2, args=("merge", "/x/ink.safetensors"), outputs=()))
    code, out, _ = run(capsys, "search", "INK")
    assert code == 0 and entry(2).id[:8] in out and entry(1).id[:8] not in out


def test_a_search_that_finds_nothing_says_so(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1))
    code, out, _ = run(capsys, "search", "nothing")
    assert code == 0 and "No entry of the History matches" in out


def test_show_gives_every_detail_and_the_command_line(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1, outputs_dropped=3))
    code, out, err = run(capsys, "show", entry(1).id[:6])
    assert (code, err) == (0, "")
    assert f"Entry: {entry(1).id}" in out
    assert "Outcome: finished (exit code 0)" in out
    assert f"Started: {local(1)}" in out and "took 12.5 s" in out
    assert "Folder: /m" in out
    assert "Command line: anima-merger merge /m/a.safetensors" in out
    assert "/m/a.safetensors  SHA-256 " + "a" * 64 in out
    assert "/m/b.safetensors  SHA-256 not known" in out
    assert "/m/out.safetensors (1.2 KB)" in out
    assert "3 more files were written" in out


def test_show_gives_the_error_of_a_failed_run(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1, outcome="failed", exit_code=1, error="no room", outputs=()))
    out = run(capsys, "show", entry(1).id)[1]
    assert "Outcome: failed (exit code 1)" in out
    assert "Error: no room" in out
    assert "Written: nothing" in out


def test_show_of_an_unknown_id_is_an_error_that_says_what_to_do(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1))
    code, _, err = run(capsys, "show", "ffffffff")
    assert code == 1
    assert "no entry of the History has the id" in err and "history list" in err


def test_a_removed_entry_is_not_listed(journal: Path, capsys: pytest.CaptureFixture[str]) -> None:
    append_entry(journal, entry(1))
    append_entry(journal, entry(2))
    remove_entry(journal, entry(1).id)
    out = run(capsys, "list")[1]
    assert "1 entry, newest first" in out and entry(1).id[:8] not in out


def test_lines_that_could_not_be_read_are_reported(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1))
    with journal.open("a", encoding="utf-8") as handle:
        handle.write("damaged\n")
        handle.write('{"v": 9}\n')
    code, out, err = run(capsys, "list")
    assert code == 0 and entry(1).id[:8] in out
    assert "1 line of the History file could not be read" in err
    assert "1 line was written by a newer version" in err


def test_a_history_file_that_cannot_be_read_is_an_error(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    journal.mkdir(parents=True)
    code, _, err = run(capsys, "list")
    assert code == 1 and "could not be read" in err


def test_a_negative_limit_is_a_usage_error(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, "list", "--limit", "-1")
    assert code == 2 and "0 or more" in err


def test_the_help_explains_what_is_recorded(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["history", "--help"]) == 0
    out = capsys.readouterr().out
    assert "10,000" in out and "--check" in out and "never" in out


def test_names_and_paths_with_controls_are_shown_safely(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1, error="bad\x1b[31m name", outcome="failed", exit_code=1))
    out = run(capsys, "show", entry(1).id)[1]
    assert "\x1b" not in out


def test_durations_are_shown_in_minutes_and_hours(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1, duration_s=185.0))
    append_entry(journal, entry(2, duration_s=3725.0))
    out = run(capsys, "list")[1]
    assert "3 min 05 s" in out and "1 h 02 min" in out


def test_a_time_is_shown_in_the_local_time_zone(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    append_entry(journal, entry(1))
    shown = datetime.strptime(local(1), "%Y-%m-%d %H:%M")
    assert shown.strftime("%Y-%m-%d %H:%M") in run(capsys, "list")[1]


def test_showing_the_history_never_creates_the_data_folder(
    journal: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(capsys, "list")[0] == 0
    assert not journal.parent.exists()
