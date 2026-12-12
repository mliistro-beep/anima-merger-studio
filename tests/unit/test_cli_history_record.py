"""Every run of an operation command is recorded in the History by the command line itself."""

import argparse
import json
import os
from pathlib import Path

import pytest

import anima_merger
from anima_merger import cli, cli_history_record, cli_merge
from anima_merger.cli import main
from anima_merger.cli_history_help import RECORDED_COMMANDS
from anima_merger.cli_history_record import command_tokens, journal_path, run_recorded
from anima_merger.core.hashing import sha256_of_file
from anima_merger.history.journal import load_journal
from anima_merger.history.model import HistoryEntry
from anima_merger.jobs.spec import KNOWN_COMMANDS
from tests.unit.merge_helpers import ckpt


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "data"
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(folder))
    return folder


@pytest.fixture
def pair(tmp_path: Path) -> tuple[Path, Path]:
    return ckpt(tmp_path, "a.safetensors", seed=1), ckpt(tmp_path, "b.safetensors", seed=2)


def entries(data_dir: Path) -> tuple[HistoryEntry, ...]:
    return load_journal(data_dir / "history.jsonl").entries


def test_a_finished_merge_is_recorded_with_its_sources_hashes_and_output(
    tmp_path: Path,
    data_dir: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    args = [
        "merge",
        "a.safetensors",
        "b.safetensors",
        "--weights",
        "global=0.5",
        "--out",
        "out.safetensors",
    ]
    assert main(args) == 0
    assert capsys.readouterr().err == ""
    (made,) = entries(data_dir)
    assert (made.command, made.args, made.cwd) == ("merge", tuple(args), tmp_path)
    assert (made.outcome, made.exit_code, made.error) == ("finished", 0, None)
    out = tmp_path / "out.safetensors"
    assert [(f.path, f.size) for f in made.outputs] == [(out, out.stat().st_size)]
    assert [(s.path, s.sha256) for s in made.sources] == [(p, sha256_of_file(p)) for p in pair]
    assert made.duration_s >= 0.0
    assert made.app_version == anima_merger.__version__


def test_a_check_run_is_not_recorded(
    tmp_path: Path, data_dir: Path, pair: tuple[Path, Path]
) -> None:
    out = tmp_path / "out.safetensors"
    assert (
        main(["merge", *map(str, pair), "--weights", "global=0.5", "--out", str(out), "--check"])
        == 0
    )
    assert not (data_dir / "history.jsonl").exists()


def test_a_failed_merge_is_recorded_with_its_error(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.safetensors"
    code = main(
        [
            "merge",
            str(missing),
            str(missing),
            "--weights",
            "global=0.5",
            "--out",
            str(tmp_path / "o.safetensors"),
        ]
    )
    assert code == 1
    (made,) = entries(data_dir)
    assert made.outcome == "failed" and made.exit_code == 1
    assert made.error is not None and "was not found" in made.error
    assert made.outputs == () and made.sources == ()
    assert "was not found" in capsys.readouterr().err


def test_a_cancelled_merge_is_recorded_as_cancelled(
    tmp_path: Path,
    data_dir: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def interrupted(*_args: object, **_kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_merge, "merge_checkpoints", interrupted)
    out = tmp_path / "out.safetensors"
    assert main(["merge", *map(str, pair), "--weights", "global=0.5", "--out", str(out)]) == 130
    (made,) = entries(data_dir)
    assert made.outcome == "cancelled"
    assert [s.path for s in made.sources] == list(pair)
    assert all(s.sha256 is None for s in made.sources)  # no output, no recipe


def test_an_unexpected_error_is_recorded_and_goes_on(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_args: object) -> int:
        raise RuntimeError("bug")

    monkeypatch.setattr(cli_merge, "run_merge", broken)
    with pytest.raises(RuntimeError):
        main(
            [
                "merge",
                "a.safetensors",
                "b.safetensors",
                "--weights",
                "global=0.5",
                "--out",
                "o.safetensors",
            ]
        )
    (made,) = entries(data_dir)
    assert (made.outcome, made.error) == ("failed", "unexpected error: RuntimeError")


def test_an_interrupt_that_escapes_the_command_is_recorded_as_cancelled(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(_args: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_merge, "run_merge", interrupted)
    with pytest.raises(KeyboardInterrupt):
        main(
            [
                "merge",
                "a.safetensors",
                "b.safetensors",
                "--weights",
                "global=0.5",
                "--out",
                "o.safetensors",
            ]
        )
    assert entries(data_dir)[0].outcome == "cancelled"


def test_a_closed_output_pipe_is_recorded_as_failed(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def closed(_args: object) -> int:
        raise BrokenPipeError

    monkeypatch.setattr(cli_merge, "run_merge", closed)
    monkeypatch.setattr(cli, "_discard_stdout", lambda: None)
    assert (
        main(
            [
                "merge",
                "a.safetensors",
                "b.safetensors",
                "--weights",
                "global=0.5",
                "--out",
                "o.safetensors",
            ]
        )
        == 141
    )
    (made,) = entries(data_dir)
    assert (made.outcome, made.exit_code, made.error) == (
        "failed",
        141,
        "the output pipe was closed",
    )


def test_a_command_that_only_shows_is_not_recorded(
    data_dir: Path, pair: tuple[Path, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["inspect", str(pair[0])]) == 0
    assert main(["recipe", str(pair[0])]) == 0
    capsys.readouterr()
    assert not (data_dir / "history.jsonl").exists()


def test_with_events_the_entry_has_the_command_line_without_the_global_option(
    tmp_path: Path,
    data_dir: Path,
    pair: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    out = tmp_path / "out.safetensors"
    argv = ["--events", "merge", *map(str, pair), "--weights", "global=0.5", "--out", str(out)]
    monkeypatch.setattr("sys.argv", ["anima-merger", *argv])
    assert main() == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines[-1]["type"] == "exit"
    (made,) = entries(data_dir)
    assert made.args == tuple(argv[1:])


def test_a_journal_that_cannot_be_written_is_a_warning_only(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    folder = tmp_path / "data"
    (folder / "history.jsonl").mkdir(parents=True)  # a folder where the file should be
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(folder))
    out = tmp_path / "out.safetensors"
    assert main(["merge", *map(str, pair), "--weights", "global=0.5", "--out", str(out)]) == 0
    err = capsys.readouterr().err
    assert "warning: this run was not recorded in the History" in err
    assert "could not be written" in err
    assert out.exists()


def test_the_data_folder_of_the_settings_is_used_without_the_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    chosen = tmp_path / "chosen"
    settings = tmp_path / "config" / "anima-merger-studio" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"version": 1, "data_dir": str(chosen)}), encoding="utf-8")
    assert journal_path() == chosen / "history.jsonl"
    assert not chosen.exists()  # finding the journal makes nothing; recording does


def test_a_damaged_settings_file_is_a_warning_only(
    tmp_path: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    settings = tmp_path / "config" / "anima-merger-studio" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text("{", encoding="utf-8")
    out = tmp_path / "out.safetensors"
    assert main(["merge", *map(str, pair), "--weights", "global=0.5", "--out", str(out)]) == 0
    assert "not recorded in the History" in capsys.readouterr().err


def test_a_value_that_cannot_be_stored_is_a_warning_only(
    tmp_path: Path,
    data_dir: Path,
    pair: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # an empty version is refused by the model
    monkeypatch.setattr("anima_merger.cli_history_record.__version__", "")
    out = tmp_path / "out.safetensors"
    assert main(["merge", *map(str, pair), "--weights", "global=0.5", "--out", str(out)]) == 0
    assert "1 value(s) cannot be stored" in capsys.readouterr().err
    assert not (data_dir / "history.jsonl").exists()


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["--events", "merge", "a"], ("merge", "a")),
        (["merge", "merge"], ("merge", "merge")),
        (["--events", "--version", "merge"], ("merge",)),
        (["other", "merge"], ("other", "merge")),
        ([], ("merge",)),
    ],
)
def test_the_command_line_starts_at_the_command(argv: list[str], expected: tuple[str]) -> None:
    assert command_tokens(argv, "merge") == expected


def test_the_recorded_commands_are_commands_of_the_app() -> None:
    assert set(KNOWN_COMMANDS) >= set(RECORDED_COMMANDS)
    assert not set(RECORDED_COMMANDS) & {
        "inspect",
        "recipe",
        "setup",
        "models",
        "library",
        "history",
    }


def _merge_args() -> argparse.Namespace:
    return argparse.Namespace(command="merge", out=None)


def test_a_working_folder_removed_before_the_run_is_a_warning_only(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def gone() -> str:
        raise FileNotFoundError("removed")

    monkeypatch.setattr(os, "getcwd", gone)
    assert run_recorded(_merge_args(), ["merge"], lambda _args: 0) == 0
    assert "not recorded in the History" in capsys.readouterr().err


def test_an_unexpected_error_while_recording_does_not_change_the_exit_code(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(cli_history_record, "build_entry", broken)
    assert run_recorded(_merge_args(), ["merge"], lambda _args: 3) == 3
    assert "not recorded in the History (RuntimeError)" in capsys.readouterr().err


def test_an_unexpected_error_while_recording_does_not_hide_the_error_of_the_command(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("bug")

    def failing(_args: argparse.Namespace) -> int:
        raise ValueError("the command's own error")

    monkeypatch.setattr(cli_history_record, "build_entry", broken)
    with pytest.raises(ValueError, match="own error"):
        run_recorded(_merge_args(), ["merge"], failing)
    capsys.readouterr()


def test_the_working_folder_is_the_one_where_the_run_started(
    tmp_path: Path, data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    start, other = tmp_path / "start", tmp_path / "other"
    start.mkdir()
    other.mkdir()
    monkeypatch.chdir(start)

    def moving(_args: argparse.Namespace) -> int:
        os.chdir(other)
        return 0

    assert run_recorded(_merge_args(), ["merge"], moving) == 0
    (made,) = entries(data_dir)
    assert made.cwd == start


@pytest.mark.parametrize(
    ("code", "outcome", "exit_code"), [(0, "finished", 0), (None, "finished", 0), (4, "failed", 4)]
)
def test_an_exit_from_inside_the_command_is_recorded_with_its_code(
    data_dir: Path, code: int | None, outcome: str, exit_code: int
) -> None:
    def leaving(_args: argparse.Namespace) -> int:
        raise SystemExit(code)

    with pytest.raises(SystemExit):
        run_recorded(_merge_args(), ["merge"], leaving)
    (made,) = entries(data_dir)
    assert (made.outcome, made.exit_code) == (outcome, exit_code)


@pytest.mark.skipif(os.name != "posix", reason="file modes")
def test_recording_makes_a_private_data_folder(data_dir: Path) -> None:
    assert run_recorded(_merge_args(), ["merge"], lambda _args: 0) == 0
    assert data_dir.stat().st_mode & 0o777 == 0o700
