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
# Without a command the script opens the window when it sees a display, and QT_QPA_PLATFORM
# counts as one (`display.py`): the e2e runs set it to offscreen, and the window would then wait
# forever. The script is run as on a computer without a display.
_DISPLAY_VARIABLES = ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")


def _no_display_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key not in _DISPLAY_VARIABLES}


def _run(*args: str | Path) -> subprocess.CompletedProcess[str]:
    if not SCRIPT.exists():
        pytest.fail(f"{SCRIPT} is missing: install the package with pip install -e '.[dev]'")
    return subprocess.run(  # noqa: S603  (fixed script path, argument list, no shell)
        [str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=TIMEOUT_SECONDS,
        check=False,
        env=_no_display_env(),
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


def test_the_script_merges_then_inspects_and_shows_the_recipe(tmp_path: Path) -> None:
    a = write_checkpoint(tmp_path / "a.safetensors", blocks=28, values="random", seed=1)
    b = write_checkpoint(tmp_path / "b.safetensors", blocks=28, values="random", seed=2)
    dest = tmp_path / "merged.safetensors"
    merged = _run(
        "merge",
        a,
        b,
        "--out",
        dest,
        "--weights",
        "global=0.5, blocks.0-13=0.2",
        "--precision",
        "bf16",
    )
    assert merged.returncode == 0, merged.stderr
    assert "Weights: global=0.5, blocks.0-13=0.2" in merged.stdout
    assert f"Written: {dest}" in merged.stdout and merged.stderr == ""
    inspected = _run("inspect", dest)
    assert inspected.returncode == 0 and "checkpoint-28" in inspected.stdout
    shown = _run("recipe", dest)
    assert shown.returncode == 0, shown.stderr
    assert "Method: weighted_sum\n" in shown.stdout
    assert "(the math, not how the images will look): certo" in shown.stdout
    assert "A  a.safetensors" in shown.stdout and "B  b.safetensors" in shown.stdout
    assert "Precision: bf16" in shown.stdout
    assert "Weights: global=0.5, blocks.0-13=0.2" in shown.stdout
    again = _run("merge", a, b, "--out", dest, "--weights", "global=0.5")
    assert again.returncode == 1 and "already exists" in again.stderr  # never overwritten


def test_the_script_converts_and_remaps_and_a_check_creates_nothing(tmp_path: Path) -> None:
    ckpt = write_checkpoint(tmp_path / "ckpt.safetensors", blocks=28, dtype="F32")
    lora = write_lora(tmp_path / "lora.safetensors", blocks=28, values="random")
    bf16 = tmp_path / "bf16.safetensors"
    assert _run("convert", ckpt, "--out", bf16, "--precision", "bf16").returncode == 0
    peft = tmp_path / "peft.safetensors"
    assert _run("convert", lora, "--out", peft, "--format", "peft").returncode == 0
    wide = tmp_path / "wide.safetensors"
    remapped = _run("remap", lora, "--out", wide, "--blocks", "40")
    assert remapped.returncode == 0 and "Source generation: 28 blocks" in remapped.stdout
    refused = _run("remap", ckpt, "--out", tmp_path / "x.safetensors", "--blocks", "40")
    assert refused.returncode == 1 and "on its own" in refused.stderr
    before = sorted(p.name for p in tmp_path.iterdir())
    checked = _run("merge", ckpt, bf16, "--out", tmp_path / "m.safetensors", "--check",
                   "--weights", "global=0.5")  # fmt: skip
    assert checked.returncode == 0 and "Check passed" in checked.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_the_script_usage_errors_exit_2_and_help_is_instant(tmp_path: Path) -> None:
    no_weights = _run("merge", tmp_path / "a", tmp_path / "b", "--out", tmp_path / "o")
    assert no_weights.returncode == 2 and "--weights" in no_weights.stderr
    helped = _run("merge", "--help")
    assert helped.returncode == 0 and "weighted_sum [certo]" in helped.stdout
