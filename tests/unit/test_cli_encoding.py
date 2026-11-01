"""A terminal that cannot show a file name must not turn the run into a traceback."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from anima_merger.cli import main
from tests.st_files import write_raw
from tests.unit.blockmap_helpers import MLP, write_const_lora

JAPANESE = "モデル"


def _run_latin1(tmp_path: Path, *argv: str | Path) -> subprocess.CompletedProcess[bytes]:
    env = {**os.environ, "PYTHONIOENCODING": "latin-1", "QT_QPA_PLATFORM": "offscreen"}
    return subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [sys.executable, "-m", "anima_merger", *(str(a) for a in argv)],
        capture_output=True,
        env=env,
        check=False,
        cwd=tmp_path,
    )


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    root = tmp_path / "loras"
    root.mkdir()
    write_const_lora(root / f"{JAPANESE}.safetensors", {MLP: 0.5})
    return root


def test_inspect_escapes_a_name_the_terminal_cannot_show(tmp_path: Path, folder: Path) -> None:
    done = _run_latin1(tmp_path, "inspect", folder)
    assert done.returncode == 0
    assert b"Traceback" not in done.stderr
    assert b"\\u30e2\\u30c7\\u30eb.safetensors" in done.stdout


def test_blockmap_escapes_the_name_even_after_the_tables_were_written(
    tmp_path: Path, folder: Path
) -> None:
    write_raw(folder / f"{JAPANESE}.broken.safetensors", b"not safetensors")
    out = tmp_path / "out"
    out.mkdir()
    done = _run_latin1(tmp_path, "blockmap", folder, "--out", out)
    assert done.returncode == 0
    assert b"Traceback" not in done.stderr
    assert JAPANESE.encode() in (out / "skipped.csv").read_bytes()  # the files are UTF-8
    assert b"\\u30e2\\u30c7\\u30eb.broken.safetensors" in done.stdout
    assert sorted(p.name for p in out.iterdir()) == [
        "files.csv",
        "groups.csv",
        "info.json",
        "skipped.csv",
    ]
    assert b"Tables written to" in done.stdout


def test_main_survives_streams_that_cannot_be_reconfigured(
    capsys: pytest.CaptureFixture[str], folder: Path
) -> None:
    # capsys streams have no usable reconfigure: main() must not need it
    assert main(["inspect", str(folder)]) == 0
    assert JAPANESE in capsys.readouterr().out
