"""The `anima-merger recipe` command: the recipe stored in a merged file, printed readable."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.recipe import RECIPE_KEY
from tests.st_files import write_safetensors
from tests.unit.merge_helpers import ckpt, merge

RELIABILITY = "Reliability of the method (the math, not how the images will look)"


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["recipe", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def merged(tmp_path: Path) -> Path:
    a = ckpt(tmp_path, "a.safetensors", seed=1)
    b = ckpt(tmp_path, "b.safetensors", seed=2)
    _, dest = merge(tmp_path, [a, b], glob=0.25, seed=42)
    return dest


def test_recipe_prints_method_sources_options_and_weights(
    merged: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(capsys, merged)
    assert (code, err) == (0, "")
    assert "Method: weighted_sum\n" in out
    assert f"{RELIABILITY}: certo" in out
    assert "A  a.safetensors" in out and "B  b.safetensors" in out
    assert "28 blocks" in out and "sha256 " in out
    assert "Precision: keep" in out and "Output prefix: net." in out
    assert "New blocks: keep_a" in out and "Seed: 42" in out
    assert "Weights: global=0.25" in out
    assert "App version: " in out


def _with_recipe_text(tmp_path: Path, text: str) -> Path:
    """A tiny valid file whose recipe metadata is exactly `text`."""
    return write_safetensors(
        tmp_path / "x.safetensors", {"w": ("F32", (1,))}, metadata={RECIPE_KEY: text}
    )


def _recipe_json(merged: Path) -> dict[str, object]:
    from anima_merger.core.io import read_header

    data: dict[str, object] = json.loads(read_header(merged).metadata[RECIPE_KEY])
    return data


def test_a_file_without_a_recipe_is_a_plain_message_and_exit_0(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = ckpt(tmp_path, "plain.safetensors")
    code, out, err = _run(capsys, plain)
    assert (code, err) == (0, "")
    assert "has no recipe" in out and "plain.safetensors" in out


def test_a_damaged_recipe_is_exit_1_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(capsys, _with_recipe_text(tmp_path, "{not json"))
    assert code == 1 and out == ""
    assert "not valid JSON" in err and "Traceback" not in err


def test_a_recipe_of_a_newer_app_is_exit_1_and_says_to_update(
    merged: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    newer = {**_recipe_json(merged), "schema_version": 99}
    code, _, err = _run(capsys, _with_recipe_text(tmp_path, json.dumps(newer)))
    assert code == 1 and "newer version" in err and "Update the app" in err


def test_weights_that_do_not_fit_the_layout_are_shown_raw_and_safely(
    merged: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = _recipe_json(merged)
    weights = dict(data["weights"])  # type: ignore[call-overload]
    weights["blocks"] = {"not_a_block\u202e": 0.5}
    data["weights"] = weights
    code, out, err = _run(capsys, _with_recipe_text(tmp_path, json.dumps(data)))
    assert (code, err) == (0, "")
    assert "Weights (raw values" in out and "\u202e" not in out
    assert "not_a_block\\u202e" in out


def test_a_missing_file_is_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, tmp_path / "nope.safetensors")
    assert code == 1 and "nope.safetensors" in err and "Traceback" not in err


def test_the_roles_of_a_three_model_merge_are_listed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    paths = [ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("abc", 1)]
    _, dest = merge(tmp_path, paths, method="add_difference", glob=1.0)
    code, out, _ = _run(capsys, dest)
    assert code == 0 and "Method: add_difference\n" in out
    assert f"{RELIABILITY}: probabile" in out
    assert "A  a.safetensors" in out and "C  c.safetensors" in out


def test_the_recipe_command_does_not_load_torch(merged: Path) -> None:
    code = (
        "import sys; from anima_merger.cli import main; "
        "r = main(['recipe', sys.argv[1]]); sys.exit(r or int('torch' in sys.modules))"
    )
    done = subprocess.run(  # noqa: S603 - fixed argument list, no shell
        [sys.executable, "-I", "-c", code, str(merged)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert "Method: weighted_sum" in done.stdout
