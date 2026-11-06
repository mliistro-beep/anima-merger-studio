"""The `anima-merger bake` command, driven through main() on tiny synthetic models."""

import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest

from anima_merger import cli_bake
from anima_merger.cli import main
from anima_merger.core.arch import detect_anima
from anima_merger.core.io import read_header
from anima_merger.core.jobs import ProgressFn
from anima_merger.core.lora_apply import bake_loras
from anima_merger.core.lora_te_split import Removal
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.weights_text import parse_weights
from tests.unit.bake_helpers import entry, make_checkpoint, make_lora, request_for
from tests.unit.cli_helpers import ClosedPipe
from tests.unit.conversion_helpers import names_in_dir, stored


def run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main(["bake", *(str(a) for a in argv)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def work(tmp_path: Path) -> Path:
    for name in ("in", "out", "te"):
        (tmp_path / name).mkdir()
    return tmp_path


@pytest.fixture
def ckpt(work: Path) -> Path:
    return make_checkpoint(work / "in", "ckpt.safetensors")


@pytest.fixture
def lora(work: Path) -> Path:
    return make_lora(work / "in", "style.safetensors", text_encoder=True)


# --- the result ----------------------------------------------------------------------------


def test_the_output_is_byte_identical_to_the_core_with_the_same_request(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = make_lora(work / "in", "second.safetensors", seed=7)
    profile = detect_anima(read_header(ckpt)).profile
    dest = work / "out" / "cli.safetensors"
    code, out, err = run(
        capsys, ckpt, "--out", dest,
        "--lora", lora, "--strength", "0.8", "--weights", "global=1, blocks.0-9=0.5",
        "--lora", other, "--strength", "-0.4",
    )  # fmt: skip
    assert (code, err) == (0, "")
    expected = work / "out" / "core.safetensors"
    request = request_for(
        ckpt,
        [
            entry(ckpt, lora, 0.8, parse_weights(profile, "global=1, blocks.0-9=0.5")),
            entry(ckpt, other, -0.4, parse_weights(profile, "global=1")),
        ],
    )
    bake_loras(request, expected, protected=[])
    assert dest.read_bytes() == expected.read_bytes()
    recipe = read_any_recipe(read_header(dest))
    assert recipe is not None and f"Written: {dest}" in out


def test_the_echo_is_printed_before_the_work_and_the_summary_after(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = bake_loras
    before: list[str] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        before.append(capsys.readouterr().out)
        return real(*args, **kwargs)

    monkeypatch.setattr(cli_bake, "bake_loras", spy)
    dest = work / "out" / "o.safetensors"
    code, out, _ = run(capsys, ckpt, "--out", dest, "--lora", lora, "--strength", "0.5")
    assert code == 0
    (echo,) = before
    assert "Bake: 1 LoRA into ckpt.safetensors (28 blocks)" in echo
    assert "  LoRA 1: style.safetensors  strength 0.5" in echo
    assert "    Weights: global=1" in echo
    assert "made for 28 blocks (a guess from its blocks; give --source-blocks" in echo
    assert f"  Output: {dest}" in echo and "  Precision: keep" in echo
    assert "  Output prefix: net." in echo and "  Hash of the sources: yes" in echo
    assert "not saved (no --te-dir)" in echo and "Written:" not in echo
    assert "Tensors: " in out and "changed by the LoRAs" in out and "Written:" in out


def test_the_summary_reports_the_zero_weight_modules_and_the_rounding_loss(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = work / "out" / "o.safetensors"
    code, out, _ = run(
        capsys, ckpt, "--out", dest, "--lora", lora, "--weights", "blocks.0-13=0",
        "--precision", "bf16", "--keep-prefix", "--no-hash",
    )  # fmt: skip
    assert code == 0
    assert "Modules not applied:" in out and "with weight 0" in out
    assert "Rounding loss of the update over" in out and "not of the images" in out
    recipe = read_any_recipe(read_header(dest))
    assert recipe is not None


def test_no_rounding_line_for_fp32(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--precision", "fp32",
    )  # fmt: skip
    assert code == 0 and "Rounding loss" not in out


def test_a_remapped_lora_says_so_in_the_echo(
    work: Path, ckpt: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_checkpoint(work / "in", "big.safetensors", blocks=40)
    small = make_lora(work / "in", "small.safetensors", blocks=28)
    code, out, _ = run(
        capsys, big, "--out", work / "out" / "o.safetensors", "--lora", small,
        "--source-blocks", "28",
    )  # fmt: skip
    assert code == 0
    assert "made for 28 blocks (as you said), moved in memory" in out


def test_a_lora_with_a_wrong_weights_text_is_refused_with_exit_1(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--weights", "blocks.99=1",
    )  # fmt: skip
    assert code == 1 and "error:" in err and out == ""
    assert names_in_dir(work / "out") == []


def test_a_lora_given_as_the_checkpoint_is_refused(
    work: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(capsys, lora, "--out", work / "out" / "o.safetensors", "--lora", lora)
    assert code == 1 and "error:" in err


def test_a_missing_file_is_exit_1_with_a_plain_message(
    work: Path, ckpt: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", work / "nope.safetensors"
    )
    assert code == 1 and "was not found" in err


# --- the checks ----------------------------------------------------------------------------


def test_check_creates_nothing_and_prints_the_findings_and_the_disk_space(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora, "--check",
        "--te-dir", work / "te",
    )  # fmt: skip
    assert (code, err) == (0, "")
    assert (
        "Disk space: the result and the text encoder files need about" in out and "free in" in out
    )
    assert "Text encoder files:" in out and "style-te.safetensors" in out
    assert "Check passed: 0 errors and 1 warning. Nothing was created." in out
    assert "(reliability: certo)" in out
    assert names_in_dir(work / "out") == [] and names_in_dir(work / "te") == []


def test_check_with_not_enough_disk_space_fails(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    code, out, err = run(capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
                         "--check")  # fmt: skip
    assert code == 1 and "not enough free disk space" in err
    assert "Check failed: 1 error and" in out


def test_check_reports_a_destination_that_exists(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = work / "out" / "o.safetensors"
    dest.write_bytes(b"mine")
    code, out, err = run(capsys, ckpt, "--out", dest, "--lora", lora, "--check")
    assert code == 1 and "already exists" in err and "Check failed: 1 error" in out
    assert dest.read_bytes() == b"mine"


@pytest.mark.parametrize("which", ["ckpt", "lora"])
def test_a_destination_that_is_a_source_is_refused_and_the_source_is_untouched(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str], which: str
) -> None:
    target = ckpt if which == "ckpt" else lora
    before = target.read_bytes()
    code, out, err = run(capsys, ckpt, "--out", target, "--lora", lora)
    assert code == 1 and "Nothing was created" in err
    assert target.read_bytes() == before and "Written:" not in out
    assert names_in_dir(work / "in") == ["ckpt.safetensors", "style.safetensors"]


def test_an_error_finding_stops_the_run_with_exit_1(
    work: Path, ckpt: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    big = make_lora(work / "in", "big.safetensors", blocks=40)  # made for more blocks
    code, out, err = run(capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", big)
    assert code == 1 and "error:" in err and "Written:" not in out
    assert names_in_dir(work / "out") == []


# --- the text encoder part -----------------------------------------------------------------


def test_without_te_dir_the_warning_says_how_to_keep_the_part(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = run(capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora)
    assert code == 0
    assert "warning:" in out and "--te-dir FOLDER" in out
    assert "Text encoder part left out: style.safetensors (196 modules)" in out


def test_te_dir_saves_the_part_byte_for_byte_and_the_warning_points_to_it(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--strength", "0.3", "--te-dir", work / "te",
    )  # fmt: skip
    assert (code, err) == (0, "")
    te = work / "te" / "style-te.safetensors"
    expected = {k: v for k, v in stored(lora).items() if k.startswith("lora_te_")}
    assert stored(te) == expected  # the strength is not applied
    assert "see 'Text encoder files'" in out and "--te-dir FOLDER" not in out
    assert f"Text encoder part saved: {te}" in out
    assert names_in_dir(work / "te") == ["style-te.safetensors"]


def test_a_lora_without_text_encoder_gets_no_file(
    work: Path, ckpt: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plain = make_lora(work / "in", "plain.safetensors")
    code, out, _ = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", plain,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 0 and names_in_dir(work / "te") == []
    assert "none of the LoRAs has a text encoder part" in out


def test_two_loras_with_the_same_name_are_refused_before_anything_is_written(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (work / "in2").mkdir()
    twin = make_lora(work / "in2", "style.safetensors", text_encoder=True, seed=8)
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora, "--lora", twin,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 1 and "same file" in err and "Rename" in err
    assert names_in_dir(work / "out") == [] and names_in_dir(work / "te") == []


def test_an_unsafe_lora_name_is_refused_before_anything_is_written(
    work: Path, ckpt: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    odd = make_lora(work / "in", "bad\nname.safetensors", text_encoder=True)
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", odd,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 1 and "control or separator character" in err
    assert names_in_dir(work / "out") == [] and names_in_dir(work / "te") == []


def test_a_te_dir_that_does_not_exist_is_refused(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "missing",
    )  # fmt: skip
    assert code == 1 and "does not exist or is not a folder" in err
    assert names_in_dir(work / "out") == []


def test_an_existing_te_file_is_never_overwritten_and_the_bake_does_not_start(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (work / "te" / "style-te.safetensors").write_bytes(b"mine")
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 1 and "already exists" in err
    assert (work / "te" / "style-te.safetensors").read_bytes() == b"mine"
    assert names_in_dir(work / "out") == []


def test_the_te_file_cannot_be_the_output_of_the_bake(
    work: Path, ckpt: Path, lora: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run(
        capsys, ckpt, "--out", work / "te" / "style-te.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 1 and "error:" in err
    assert names_in_dir(work / "te") == []


# --- Ctrl+C, a failure and the pipe ---------------------------------------------------------


def _interrupt(monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    real = bake_loras

    def interrupted(*args: Any, progress: ProgressFn | None, **kwargs: Any) -> Any:
        def fail(done: int, total: int) -> None:
            raise error

        return real(*args, progress=fail, **kwargs)

    monkeypatch.setattr(cli_bake, "bake_loras", interrupted)


def test_ctrl_c_during_the_bake_leaves_nothing_and_exits_130(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, KeyboardInterrupt())
    code, out, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 130 and "Written:" not in out
    assert "cancelled" in err and "Traceback" not in err
    assert names_in_dir(work / "out") == [] and names_in_dir(work / "te") == []


def test_a_failure_during_the_bake_removes_the_text_encoder_files_too(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, OSError(28, "No space left on device"))
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 1 and "error:" in err
    assert names_in_dir(work / "out") == [] and names_in_dir(work / "te") == []


def test_a_te_file_that_cannot_be_removed_is_named(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _interrupt(monkeypatch, KeyboardInterrupt())
    te = work / "te" / "style-te.safetensors"
    monkeypatch.setattr(cli_bake, "remove_written", lambda files: Removal((), (), (te,)))
    code, _, err = run(
        capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora,
        "--te-dir", work / "te",
    )  # fmt: skip
    assert code == 130 and f"Could not remove {te}: delete it by hand" in err


@pytest.mark.parametrize("fail_on_write", [True, False])
def test_a_closed_output_pipe_ends_a_bake_with_141(
    work: Path,
    ckpt: Path,
    lora: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_write: bool,
) -> None:
    monkeypatch.setattr(os, "dup2", lambda src, dst: None)
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=fail_on_write))
    code, _, _ = run(capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", lora)
    assert code == 141 and capsys.readouterr().err == ""
    assert names_in_dir(work / "out") == []  # the pipe closed at the echo, before any work


def test_names_with_bidi_characters_are_escaped_in_the_echo(
    work: Path, ckpt: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    evil = make_lora(work / "in", "evil‮txt.safetensors")
    code, out, err = run(capsys, ckpt, "--out", work / "out" / "o.safetensors", "--lora", evil)
    assert code == 0, err
    assert "‮" not in out and "\\u202e" in out


def test_a_lora_stamped_by_remap_says_the_stamp_decided_its_generation(
    work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from anima_merger.core.remap_lora import remap_lora

    small = make_lora(work / "in", "small.safetensors", blocks=28)
    remap_lora(read_header(small), work / "in" / "stamped.safetensors", 40, protected=[])
    big = make_checkpoint(work / "in", "big.safetensors", blocks=52)
    code, out, err = run(
        capsys, big, "--out", work / "out" / "o.safetensors", "--lora",
        work / "in" / "stamped.safetensors",
    )  # fmt: skip
    assert code == 0, err
    assert "(from the remap stamp of the file)" in out
