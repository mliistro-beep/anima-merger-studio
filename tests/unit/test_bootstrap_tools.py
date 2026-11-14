"""Finding a system Python that can create the venv, and git."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from anima_merger.bootstrap.plan import MIN_PYTHON, PYTHON_CANDIDATES
from anima_merger.bootstrap.tools import (
    PROBE_TIMEOUT_S,
    VERSION_PROBE,
    find_git,
    find_python,
    which_absolute,
)


def which_from(found: dict[str, str]) -> Any:
    return lambda name: found.get(name)


def runner_with(versions: dict[str, str | int | Exception]) -> Any:
    """A fake `subprocess.run`: per interpreter path, the printed version, an exit code or an
    exception to raise."""
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, options))
        answer = versions[command[0]]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return subprocess.CompletedProcess(command, answer, "", "no venv")
        return subprocess.CompletedProcess(command, 0, answer + "\n", "")

    run.calls = calls  # type: ignore[attr-defined]
    return run


def same(path: str) -> str:
    return path


def test_the_first_usable_candidate_wins() -> None:
    which = which_from({"python3.13": "/usr/bin/python3.13", "python3.14": "/usr/bin/python3.14"})
    run = runner_with({"/usr/bin/python3.13": "3.13", "/usr/bin/python3.14": "3.14"})
    assert find_python(which, run, same) == "/usr/bin/python3.13"


def test_a_python_that_is_too_old_is_skipped() -> None:
    which = which_from({"python3": "/usr/bin/python3", "python": "/opt/python"})
    run = runner_with({"/usr/bin/python3": "3.11", "/opt/python": "3.12"})
    assert find_python(which, run, same) == "/opt/python"
    assert MIN_PYTHON == (3, 12)


@pytest.mark.parametrize(
    "answer",
    [1, "", "three.twelve", "3", OSError("gone"), subprocess.TimeoutExpired("python", 15)],
)
def test_a_python_that_cannot_make_a_venv_or_answers_badly_is_skipped(answer: Any) -> None:
    which = which_from({"python3.12": "/a/python3.12", "python3.13": "/b/python3.13"})
    run = runner_with({"/a/python3.12": answer, "/b/python3.13": "3.13"})
    assert find_python(which, run, same) == "/b/python3.13"


def test_without_a_usable_python_there_is_none() -> None:
    assert find_python(which_from({}), runner_with({}), same) is None
    which = which_from({"python3": "/usr/bin/python3"})
    assert find_python(which, runner_with({"/usr/bin/python3": "3.9"}), same) is None


def test_names_that_lead_to_the_same_interpreter_are_probed_once() -> None:
    which = which_from({"python3.14": "/usr/bin/python3.14", "python3": "/usr/bin/python3"})
    run = runner_with({"/usr/bin/python3.14": 1})
    assert find_python(which, run, lambda path: "/usr/bin/python3.14") is None
    assert len(run.calls) == 1


def test_the_probe_is_an_argument_list_with_a_timeout_and_a_clean_environment() -> None:
    which = which_from({"python3.12": "/usr/bin/python3.12"})
    run = runner_with({"/usr/bin/python3.12": "3.12"})

    find_python(which, run, same, environment={"PATH": "/usr/bin", "PYTHONPATH": "/evil"})

    command, options = run.calls[0]
    assert command == ["/usr/bin/python3.12", "-I", "-c", VERSION_PROBE]
    assert options["timeout"] == PROBE_TIMEOUT_S
    assert "PYTHONPATH" not in options["env"]
    assert options["env"]["PATH"] == "/usr/bin"
    assert options.get("shell") is not True
    # ensurepip is what `python -m venv` needs to put pip in the venv; Debian ships it apart.
    assert "ensurepip" in VERSION_PROBE
    assert "venv" in VERSION_PROBE


def test_the_candidates_are_tried_in_the_planned_order() -> None:
    which = which_from({name: f"/bin/{name}" for name in PYTHON_CANDIDATES})
    run = runner_with({f"/bin/{name}": 1 for name in PYTHON_CANDIDATES})
    find_python(which, run, same)
    assert [command[0] for command, _ in run.calls] == [f"/bin/{n}" for n in PYTHON_CANDIDATES]


def test_the_real_interpreter_of_the_tests_answers_the_probe() -> None:
    done = subprocess.run(
        [sys.executable, "-I", "-c", VERSION_PROBE], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == f"{sys.version_info[0]}.{sys.version_info[1]}"


def test_a_relative_result_from_the_path_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The steps run in the data folder: a relative path would name another program there.
    monkeypatch.chdir(tmp_path)
    run = runner_with({str(tmp_path / "bin/python3.12"): "3.12"})
    assert find_python(which_from({"python3.12": "bin/python3.12"}), run, same) == str(
        tmp_path / "bin/python3.12"
    )
    assert find_git(which_from({"git": "./git"})) == str(tmp_path / "git")


def test_relative_and_empty_entries_of_the_path_are_not_searched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = tmp_path / "downloads"
    safe = tmp_path / "bin"
    for folder in (here, safe):
        folder.mkdir()
        program = folder / "sometool"
        program.write_text("#!/bin/sh\n")
        program.chmod(0o755)
    (here / "onlyhere").write_text("#!/bin/sh\n")
    (here / "onlyhere").chmod(0o755)
    monkeypatch.chdir(here)

    monkeypatch.setenv("PATH", f":.:{safe}")
    assert which_absolute("sometool") == str(safe / "sometool")
    assert which_absolute("onlyhere") is None
    monkeypatch.setenv("PATH", "")
    assert which_absolute("sometool") is None
    monkeypatch.delenv("PATH")
    assert which_absolute("sometool") is None


def test_git_is_looked_up_on_the_path() -> None:
    assert find_git(which_from({"git": "/usr/bin/git"})) == "/usr/bin/git"
    assert find_git(which_from({})) is None
