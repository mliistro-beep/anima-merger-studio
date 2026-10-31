"""The installed `anima-merger` console script, run as a real process on synthetic files."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.synthetic import write_checkpoint, write_lora

pytestmark = pytest.mark.integration

SCRIPT = Path(sys.executable).parent / "anima-merger"
TIMEOUT_SECONDS = 60


def _run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    if not SCRIPT.exists():
        pytest.fail(f"{SCRIPT} is missing: install the package with pip install -e '.[dev]'")
    return subprocess.run(  # noqa: S603  (fixed script path, argument list, no shell)
        [str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
    )


def test_the_script_inspects_a_folder_and_writes_the_csv(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    write_checkpoint(models / "ckpt.safetensors", blocks=28)
    write_lora(models / "lora.safetensors", blocks=28)
    dest = tmp_path / "census.csv"
    done = _run("inspect", models, "--csv", dest)
    assert done.returncode == 0, done.stderr
    assert "Summary: 2 files inspected" in done.stdout
    assert "checkpoint-28" in done.stdout and "kohya" in done.stdout
    assert f"CSV written: {dest}" in done.stdout
    assert dest.read_text(encoding="utf-8").startswith("path,kind,group")
    assert done.stderr == ""


def test_the_script_reports_a_missing_path_with_exit_code_1(tmp_path: Path) -> None:
    done = _run("inspect", tmp_path / "missing")
    assert done.returncode == 1
    assert done.stderr.startswith("anima-merger: error: ")


def test_the_script_without_arguments_prints_help_and_exits_2() -> None:
    done = _run()
    assert done.returncode == 2 and "usage: anima-merger" in done.stdout


def test_a_closed_output_pipe_ends_quietly_with_exit_code_141(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    write_checkpoint(models / "ckpt.safetensors", blocks=28)
    read_end, write_end = os.pipe()
    os.close(read_end)  # the reader (like `head`) is gone before the program writes
    try:
        done = subprocess.run(  # noqa: S603  (fixed script path, argument list, no shell)
            [str(SCRIPT), "inspect", str(models)],
            stdout=write_end,
            stderr=subprocess.PIPE,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    finally:
        os.close(write_end)
    assert done.returncode == 141
    assert "Traceback" not in done.stderr and "BrokenPipe" not in done.stderr
    assert done.stderr == ""
