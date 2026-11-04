"""The `anima-merger remap` command, driven through main() on tiny synthetic models."""

import os
import sys
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_remap
from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.lora_format import IdentifiedLora, identify_lora
from anima_merger.core.remap_lora import remap_lora
from tests.synthetic import write_checkpoint, write_lora
from tests.unit.cli_helpers import ClosedPipe


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["remap", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_remap_moves_a_lora_to_a_larger_generation_and_says_which_source_it_used(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28, values="random")
    dest = tmp_path / "lora40.safetensors"
    code, out, err = _run(capsys, source, "--out", dest, "--blocks", "40")
    assert (code, err) == (0, "")
    assert "Source generation: 28 blocks" in out and "Target generation: 40 blocks" in out
    assert f"Written: {dest}" in out
    identified = identify_lora(read_header(dest))
    assert isinstance(identified, IdentifiedLora)


def test_remap_prints_the_warnings_of_the_core_and_still_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28, values="random")
    dest = tmp_path / "lora40.safetensors"
    code, out, _ = _run(capsys, source, "--out", dest, "--blocks", "40")
    assert code == 0
    assert any(line.startswith("warning: ") for line in out.splitlines())
    assert dest.exists()


def test_remap_with_source_blocks_does_not_warn_about_a_guess(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28, values="random")
    code, out, _ = _run(
        capsys, source, "--out", tmp_path / "o.safetensors", "--blocks", "52",
        "--source-blocks", "40",
    )  # fmt: skip
    assert code == 0 and "Source generation: 40 blocks" in out
    assert "was taken to be the smallest" not in out


def test_remap_of_a_checkpoint_prints_the_explanation_and_exits_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_checkpoint(tmp_path / "ckpt.safetensors", blocks=28)
    dest = tmp_path / "o.safetensors"
    code, out, err = _run(capsys, source, "--out", dest, "--blocks", "40")
    assert code == 1 and out == ""
    assert "is not remapped to 40 blocks on its own" in err
    assert "Merge it with a larger model" in err and "Traceback" not in err
    assert not dest.exists()


def test_remap_to_the_same_generation_says_there_is_nothing_to_do(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28)
    code, _, err = _run(capsys, source, "--out", tmp_path / "o.safetensors", "--blocks", "28")
    assert code == 1 and "nothing to do" in err.lower()


def test_remap_to_a_smaller_or_unknown_generation_is_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=40)
    for blocks in ("28", "33"):
        code, _, err = _run(capsys, source, "--out", tmp_path / "o.safetensors", "--blocks", blocks)
        assert code == 1 and err.startswith("anima-merger: error: ")
    assert not (tmp_path / "o.safetensors").exists()


def test_remap_without_blocks_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = write_lora(tmp_path / "lora.safetensors", blocks=28)
    code, _, err = _run(capsys, source, "--out", tmp_path / "o.safetensors")
    assert code == 2 and "--blocks" in err
    code, _, err = _run(capsys, source, "--blocks", "40")
    assert code == 2 and "--out" in err


def test_remap_of_a_file_that_is_not_anima_is_exit_1_with_a_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "junk.safetensors").write_bytes(b"not a safetensors file")
    code, _, err = _run(capsys, tmp_path / "junk.safetensors", "--out", tmp_path / "o.safetensors",
                        "--blocks", "40")  # fmt: skip
    assert code == 1 and "junk.safetensors" in err and "Traceback" not in err


def test_ctrl_c_during_a_remap_leaves_nothing_and_exits_130(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = remap_lora

    def interrupted(*args: Any, progress: ProgressFn | None, **kwargs: Any) -> Any:
        def press_ctrl_c(done: int, total: int) -> None:
            raise KeyboardInterrupt

        return real(*args, progress=press_ctrl_c, **kwargs)

    monkeypatch.setattr(cli_remap, "remap_lora", interrupted)
    source = write_lora(tmp_path / "lora.safetensors", blocks=28, values="random")
    code, out, err = _run(capsys, source, "--out", tmp_path / "o.safetensors", "--blocks", "40")
    assert code == 130 and out == "" and "cancelled" in err
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lora.safetensors"]


@pytest.mark.parametrize("fail_on_write", [True, False])
def test_a_closed_output_pipe_ends_a_remap_with_141(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_write: bool,
) -> None:
    monkeypatch.setattr(os, "dup2", lambda src, dst: None)
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=fail_on_write))
    source = write_lora(tmp_path / "lora.safetensors", blocks=28)
    code, _, _ = _run(capsys, source, "--out", tmp_path / "o.safetensors", "--blocks", "40")
    assert code == 141 and capsys.readouterr().err == ""
