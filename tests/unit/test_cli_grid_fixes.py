"""`grid`: how a stopped run says to resume, the size of the job, and the order of what is made."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.preview.grid_folder import GRID_FILE
from anima_merger.preview.merge_job import MergeJobError
from tests.unit.generate_helpers import checkpoint, data_dir, link_models, make_home
from tests.unit.grid_helpers import GridChild, use_grid


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = make_home(tmp_path, monkeypatch)
    link_models(home)
    return home


def run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = main(["grid", *argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def base(home: Path, *more: str) -> list[str]:
    return ["--model", str(checkpoint(home)), "--prompt", "a red cat", *more]


def default_folder(home: Path) -> Path:
    return data_dir(home) / "generated" / "grid_anima_20261115-103005"


@pytest.mark.parametrize("how", ["fail", "interrupt", "keep"])
def test_without_out_the_message_gives_the_folder_to_pass_to_resume(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    options = {"fail": {"fail_after": 1}, "interrupt": {"interrupt_after": 1}, "keep": {"keep": 2}}
    use_grid(monkeypatch, lambda launch: GridChild(launch, **options[how]))  # type: ignore[arg-type]

    _, _, err = run(capsys, *base(home, "--x", "seed=1,2,3"))

    assert f"run the same command with --out {default_folder(home)}" in err
    assert "same command again" not in err


def test_the_folder_to_resume_is_quoted_for_the_shell_and_has_no_control_characters() -> None:
    from anima_merger.cli_grid_format import resume_text

    text = resume_text(Path("/a b/grid\x1b[31m"), out_given=False)

    assert text.startswith("To resume the rest, run the same command with --out '/a b/grid")
    assert "\x1b" not in text
    assert (
        resume_text(Path("/g"), out_given=True) == "Run the same command again to resume the rest"
    )


@pytest.mark.parametrize("how", ["fail", "interrupt"])
def test_with_out_the_same_command_resumes(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    options = {"fail": {"fail_after": 1}, "interrupt": {"interrupt_after": 1}}
    use_grid(monkeypatch, lambda launch: GridChild(launch, **options[how]))  # type: ignore[arg-type]

    _, _, err = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2,3"))

    assert "Run the same command again to resume the rest" in err


def test_a_job_over_the_limit_stops_before_the_files_are_hashed(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)
    monkeypatch.setattr("anima_merger.preview.grid_job.MAX_GRID_JOB_BYTES", 2000)

    def hashed(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the files were hashed")

    monkeypatch.setattr("anima_merger.cli_grid.hash_paths", hashed)

    code, _, err = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2,3"))

    assert code == 1 and "too large" in err
    assert "Shorten the prompt" in err and "fewer cells" in err
    assert spawner.launches == [] and not (home / "g").exists()


def test_a_job_within_the_limit_is_made(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    code, _, _ = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2,3"))

    assert code == 0 and (home / "g" / GRID_FILE).is_file()


def test_a_job_file_that_cannot_be_made_leaves_no_folder_and_no_grid_file(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    spawner = use_grid(monkeypatch)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise MergeJobError("the work folder cannot be used")

    monkeypatch.setattr("anima_merger.cli_grid.create_grid_job_file", refuse)

    code, _, err = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2"))

    assert code == 1 and "work folder" in err
    assert spawner.launches == [] and not (home / "g").exists()


def test_a_work_folder_that_cannot_be_cleaned_leaves_no_grid_file(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_grid(monkeypatch)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise MergeJobError("the work folder cannot be cleaned")

    monkeypatch.setattr("anima_merger.cli_grid.clean_work_folder", refuse)

    code, _, _ = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2"))

    assert code == 1 and not (home / "g").exists()


def test_the_job_file_is_removed_when_the_grid_file_cannot_be_written(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.preview.grid_folder import GridFolderError

    use_grid(monkeypatch)

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise GridFolderError("the grid file cannot be written")

    monkeypatch.setattr("anima_merger.cli_grid.write_grid_file", refuse)

    code, _, _ = run(capsys, *base(home, "--out", str(home / "g"), "--x", "seed=1,2"))

    assert code == 1 and list((data_dir(home) / "work").iterdir()) == []
