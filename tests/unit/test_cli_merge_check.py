"""Findings, `--check`, destination problems, Ctrl+C and a closed pipe for `merge`."""

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_merge
from anima_merger.cli import main
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.merge_ckpt import merge_checkpoints
from tests.synthetic import write_lora
from tests.unit.cli_helpers import ClosedPipe
from tests.unit.merge_helpers import ckpt


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["merge", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _names(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


@pytest.fixture
def models(tmp_path: Path) -> dict[str, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return {
        "a": ckpt(folder, "a.safetensors", seed=1),
        "b": ckpt(folder, "b.safetensors", seed=2),
        "big": ckpt(folder, "big.safetensors", blocks=40, seed=3),
    }


@pytest.fixture
def out_dir(tmp_path: Path) -> Path:
    folder = tmp_path / "out"
    folder.mkdir()
    return folder


# --- findings ----------------------------------------------------------------------------


def test_an_error_finding_stops_the_merge_with_exit_1_and_creates_nothing(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(
        capsys, models["a"], models["big"], "--out", out_dir / "o.safetensors",
        "--weights", "global=0.5",
    )  # fmt: skip
    assert code == 1
    assert "Merge: weighted_sum" in out and "Written:" not in out  # understood, then refused
    assert "put the larger" in err.lower() or "larger" in err
    assert "(reliability: certo)" in err and "Traceback" not in err
    assert "not started" in err
    assert _names(out_dir) == []


def test_a_warning_is_printed_with_its_label_and_the_merge_goes_on(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = out_dir / "o.safetensors"
    code, out, err = _run(
        capsys, models["big"], models["a"], "--out", dest, "--weights", "global=0.5"
    )
    assert (code, err) == (0, "")
    labelled = [
        line
        for line in out.splitlines()
        if line.startswith("warning: ") and line.endswith("(reliability: da verificare su Anima)")
    ]
    assert len(labelled) == 1  # printed once, not again with the result warnings
    assert out.index("warning: ") < out.index("Written: ")
    assert dest.exists()


# --- --check -----------------------------------------------------------------------------


def test_check_prints_what_was_understood_and_creates_nothing(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(
        capsys, models["a"], models["b"], "--out", out_dir / "o.safetensors",
        "--weights", "global=0.5", "--check",
    )  # fmt: skip
    assert (code, err) == (0, "")
    assert "Merge: weighted_sum" in out and "  Weights: global=0.5" in out
    assert "Check passed: 0 errors and 0 warnings. Nothing was created." in out
    assert "Written:" not in out
    assert _names(out_dir) == []


def test_check_with_errors_exits_1_and_lists_them(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(
        capsys, models["a"], models["big"], "--out", out_dir / "o.safetensors",
        "--weights", "global=0.5", "--check",
    )  # fmt: skip
    assert code == 1 and "Check failed: 1 error and 0 warnings" in out
    assert "(reliability: certo)" in err
    assert _names(out_dir) == []


def test_check_with_warnings_still_exits_0(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(
        capsys, models["big"], models["a"], "--out", out_dir / "o.safetensors",
        "--weights", "global=0.5", "--check",
    )  # fmt: skip
    assert code == 0 and "Check passed: 0 errors and 1 warning." in out
    assert _names(out_dir) == []


def test_check_reports_unfinished_files_left_beside_the_destination(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    leftover = out_dir / "o.safetensors.0123456789abcdef.partial"
    leftover.write_bytes(b"half")
    code, out, _ = _run(
        capsys, models["a"], models["b"], "--out", out_dir / "o.safetensors",
        "--weights", "global=0.5", "--check",
    )  # fmt: skip
    assert code == 0 and "unfinished file" in out and "1 warning." in out
    assert leftover.read_bytes() == b"half"


@pytest.mark.parametrize("check", [True, False])
def test_an_existing_destination_is_refused_and_left_untouched(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str], check: bool
) -> None:
    dest = out_dir / "o.safetensors"
    dest.write_bytes(b"precious")
    extra = ["--check"] if check else []
    code, _, err = _run(
        capsys, models["a"], models["b"], "--out", dest, "--weights", "global=0.5", *extra
    )
    assert code == 1 and "already exists" in err
    assert dest.read_bytes() == b"precious" and _names(out_dir) == ["o.safetensors"]


def test_a_destination_that_is_a_source_is_refused(
    models: dict[str, Path], capsys: pytest.CaptureFixture[str]
) -> None:
    before = models["a"].read_bytes()
    code, _, err = _run(
        capsys, models["a"], models["b"], "--out", models["a"], "--weights", "global=0.5", "--check"
    )
    assert code == 1 and err.startswith("anima-merger: error: ")
    assert models["a"].read_bytes() == before


def test_a_destination_without_the_safetensors_suffix_is_refused(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _run(
        capsys, models["a"], models["b"], "--out", out_dir / "o.bin", "--weights", "global=0.5"
    )
    assert code == 1 and ".safetensors" in err and _names(out_dir) == []


# --- input errors ------------------------------------------------------------------------


def test_a_missing_model_a_lora_and_a_junk_file_are_exit_1_without_traceback(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    junk = out_dir.parent / "junk.safetensors"
    junk.write_bytes(b"not a safetensors file")
    for bad in (out_dir.parent / "missing.safetensors", junk):
        code, out, err = _run(
            capsys, models["a"], bad, "--out", out_dir / "o.safetensors", "--weights", "global=1"
        )
        assert code == 1 and out == "" and bad.name in err and "Traceback" not in err
    assert _names(out_dir) == []


# --- Ctrl+C and the pipe -----------------------------------------------------------------


def test_ctrl_c_during_the_merge_leaves_nothing_and_exits_130(
    models: dict[str, Path],
    out_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = merge_checkpoints

    def interrupted(*args: Any, progress: ProgressFn | None, **kwargs: Any) -> Any:
        def press_ctrl_c(done: int, total: int) -> None:
            raise KeyboardInterrupt

        return real(*args, progress=press_ctrl_c, **kwargs)

    monkeypatch.setattr(cli_merge, "merge_checkpoints", interrupted)
    code, out, err = _run(
        capsys, models["a"], models["b"], "--out", out_dir / "o.safetensors",
        "--weights", "global=0.5",
    )  # fmt: skip
    assert code == 130 and "Written:" not in out
    assert "cancelled" in err and "Traceback" not in err
    assert _names(out_dir) == []  # not even a .partial


@pytest.mark.parametrize("fail_on_write", [True, False])
def test_a_closed_output_pipe_ends_a_merge_with_141(
    models: dict[str, Path],
    out_dir: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_write: bool,
) -> None:
    monkeypatch.setattr(os, "dup2", lambda src, dst: None)
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=fail_on_write))
    code, _, _ = _run(
        capsys, models["a"], models["b"], "--out", out_dir / "o.safetensors",
        "--weights", "global=0.5",
    )  # fmt: skip
    assert code == 141 and capsys.readouterr().err == ""
    assert _names(out_dir) == []  # the pipe closed at the echo, before any work


def test_names_with_bidi_or_invalid_bytes_are_escaped_in_everything_printed(
    tmp_path: Path, models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = tmp_path / "odd"
    folder.mkdir()
    bidi = ckpt(folder, "evil‮txt.safetensors", seed=4)
    bad = ckpt(folder, os.fsdecode(b"bad\xff.safetensors"), seed=5)
    dest = out_dir / "x‮y.safetensors"
    code, out, err = _run(capsys, bidi, bad, "--out", dest, "--weights", "global=0.5")
    assert code == 0, err
    for shown in (out, err):
        assert "‮" not in shown and "\udcff" not in shown
    assert "evil\\u202etxt.safetensors" in out and "bad\\udcff.safetensors" in out
    assert "x\\u202ey.safetensors" in out


def test_a_lora_given_as_a_model_is_refused_with_a_message(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lora = write_lora(out_dir.parent / "lora.safetensors", blocks=28)
    code, out, err = _run(
        capsys, models["a"], lora, "--out", out_dir / "o.safetensors", "--weights", "global=1"
    )
    assert code == 1 and "Written:" not in out  # understood first, then refused
    assert "lora.safetensors" in err and "Traceback" not in err
    assert _names(out_dir) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
@pytest.mark.parametrize("check", [True, False])
def test_a_folder_that_cannot_be_written_is_refused_with_its_own_message(
    models: dict[str, Path], out_dir: Path, capsys: pytest.CaptureFixture[str], check: bool
) -> None:
    out_dir.chmod(0o500)
    try:
        extra = ["--check"] if check else []
        code, out, err = _run(
            capsys, models["a"], models["b"], "--out", out_dir / "o.safetensors",
            "--weights", "global=0.5", *extra,
        )  # fmt: skip
    finally:
        out_dir.chmod(0o700)
    assert code == 1 and "Written:" not in out and "Check passed" not in out
    assert "not writable" in err and "Traceback" not in err
    assert _names(out_dir) == []
