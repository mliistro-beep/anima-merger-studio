"""The `anima-merger convert` command, driven through main() on tiny synthetic models."""

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_convert
from anima_merger.cli import main
from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.precision import convert_precision
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.cli_helpers import ClosedPipe


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["convert", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_convert_precision_writes_a_new_file_in_that_precision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, dtype="F32", values="random")
    dest = tmp_path / "out.safetensors"
    code, out, err = _run(capsys, source, "--out", dest, "--precision", "bf16")
    assert (code, err) == (0, "")
    assert f"Written: {dest}" in out
    dtypes = {info.dtype for info in read_header(dest).tensors.values()}
    assert "BF16" in dtypes and "F32" not in dtypes
    assert read_header(source).tensors  # the source is untouched and still readable


def test_convert_format_turns_a_kohya_lora_into_peft(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28, fmt="kohya", values="random")
    dest = tmp_path / "peft.safetensors"
    code, out, err = _run(capsys, source, "--out", dest, "--format", "peft")
    assert (code, err) == (0, "")
    assert f"Written: {dest}" in out
    identified = identify_lora(read_header(dest))
    assert isinstance(identified, IdentifiedLora) and identified.parsed.file_format == "peft"


def test_convert_prefix_renames_the_keys_of_a_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, prefix="net.")
    dest = tmp_path / "comfy.safetensors"
    code, out, err = _run(capsys, source, "--out", dest, "--prefix", "model.diffusion_model.")
    assert (code, err) == (0, "")
    assert f"Written: {dest}" in out
    assert detect_anima(read_header(dest)).prefix == "model.diffusion_model."


def test_convert_needs_exactly_one_of_precision_format_and_prefix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28)
    dest = tmp_path / "out.safetensors"
    code, _, err = _run(capsys, source, "--out", dest)
    assert code == 2 and "one of the arguments --precision --format --prefix" in err
    code, _, err = _run(capsys, source, "--out", dest, "--precision", "bf16", "--prefix", "net.")
    assert code == 2 and "not allowed with argument" in err
    assert not dest.exists()


def test_convert_refuses_keep_as_a_precision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28)
    code, _, err = _run(capsys, source, "--out", tmp_path / "o.safetensors", "--precision", "keep")
    assert code == 2 and "invalid choice" in err


def test_convert_prints_the_warnings_and_still_writes_the_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, dtype="F32", values="random")
    dest = tmp_path / "fp8.safetensors"
    code, out, err = _run(capsys, source, "--out", dest, "--precision", "fp8")
    assert (code, err) == (0, "")
    warning_lines = [line for line in out.splitlines() if line.startswith("warning: ")]
    assert warning_lines and "fp8" in warning_lines[0]
    assert out.index("warning: ") < out.index("Written: ")  # the user reads it before the result
    assert dest.exists()


def test_convert_fp8_of_a_lora_is_refused_with_exit_1_and_nothing_is_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28, values="random")
    dest = tmp_path / "out.safetensors"
    code, out, err = _run(capsys, source, "--out", dest, "--precision", "fp8")
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: ") and "LoRA" in err and "Traceback" not in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lora.safetensors"]


def test_convert_a_missing_file_is_exit_1_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _run(
        capsys,
        tmp_path / "missing.safetensors",
        "--out",
        tmp_path / "o.safetensors",
        "--prefix",
        "net.",
    )
    assert code == 1 and "missing.safetensors" in err and "Traceback" not in err


def test_convert_never_overwrites_an_existing_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, dtype="F32")
    dest = write_checkpoint(tmp_path / "out.safetensors", blocks=28)
    before = dest.read_bytes()
    code, _, err = _run(capsys, source, "--out", dest, "--precision", "bf16")
    assert code == 1 and "already exists" in err
    assert dest.read_bytes() == before


def test_convert_refuses_the_source_as_its_own_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, dtype="F32")
    before = source.read_bytes()
    code, _, _ = _run(capsys, source, "--out", source, "--precision", "bf16")
    assert code == 1 and source.read_bytes() == before


def test_convert_prefix_to_the_same_prefix_says_there_is_nothing_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, prefix="net.")
    code, _, err = _run(capsys, source, "--out", tmp_path / "o.safetensors", "--prefix", "net.")
    assert code == 1 and "nothing to do" in err


def test_ctrl_c_during_a_conversion_leaves_nothing_and_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = convert_precision

    def interrupted(*args: Any, progress: ProgressFn | None, **kwargs: Any) -> Any:
        def press_ctrl_c(done: int, total: int) -> None:
            raise KeyboardInterrupt

        return real(*args, progress=press_ctrl_c, **kwargs)

    monkeypatch.setattr(cli_convert, "convert_precision", interrupted)
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, dtype="F32", values="random")
    code, out, err = _run(
        capsys, source, "--out", tmp_path / "o.safetensors", "--precision", "bf16"
    )
    assert code == 130 and out == ""
    assert "cancelled" in err and "Traceback" not in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["src.safetensors"]  # no .partial


@pytest.mark.parametrize("fail_on_write", [True, False])
def test_a_closed_output_pipe_ends_a_conversion_with_141(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_write: bool,
) -> None:
    monkeypatch.setattr(os, "dup2", lambda src, dst: None)
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=fail_on_write))
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, dtype="F32")
    code, _, _ = _run(capsys, source, "--out", tmp_path / "o.safetensors", "--precision", "bf16")
    assert code == 141
    assert capsys.readouterr().err == ""


def test_convert_escapes_the_bidi_and_non_utf8_names_it_prints(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "src.safetensors", blocks=28, dtype="F32")
    dest = tmp_path / "evil\u202etxt.safetensors"
    code, out, _ = _run(capsys, source, "--out", dest, "--precision", "bf16")
    assert code == 0 and "\u202e" not in out and "evil\\u202etxt.safetensors" in out
    bad = tmp_path / os.fsdecode(b"bad\xff.safetensors")
    code, out, _ = _run(capsys, source, "--out", bad, "--precision", "fp16")
    assert code == 0 and "\udcff" not in out and "bad\\udcff.safetensors" in out
    code, _, err = _run(capsys, bad, "--out", tmp_path / "o.safetensors", "--prefix", "net.")
    assert code == 1 and "\udcff" not in err and "Traceback" not in err
