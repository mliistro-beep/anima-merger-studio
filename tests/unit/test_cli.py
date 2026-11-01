"""The `anima-merger inspect` command, driven through main() on synthetic files."""

import csv
import os
import runpy
import sys
from pathlib import Path

import pytest

from anima_merger import __version__
from anima_merger import cli as cli_module
from anima_merger.cli import main
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect import InspectResult
from anima_merger.core.jobs import ProgressFn
from tests.st_files import write_raw, write_safetensors
from tests.synthetic import write_checkpoint, write_lora
from tests.unit import inspect_helpers
from tests.unit.arch_helpers import add_connector, tiny_shapes, write_shapes
from tests.unit.cli_helpers import ClosedPipe


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _ckpt(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_checkpoint(path, blocks=28)


def _lines_for(out: str, name: str) -> list[str]:
    return [line for line in out.splitlines() if line.endswith(name)]


# --- top level ---------------------------------------------------------------------------


def test_without_a_subcommand_it_prints_help_and_returns_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, _ = _run(capsys)
    assert code == 2
    assert "usage: anima-merger" in out and "inspect" in out


def test_version_prints_the_package_version(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(capsys, "--version")
    assert code == 0
    assert __version__ in out


def test_an_unknown_option_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, "inspect", "--bogus", ".")
    assert code == 2 and "usage:" in err


def test_inspect_needs_at_least_one_path(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = _run(capsys, "inspect")
    assert code == 2 and "PATH" in err


def test_help_explains_options_and_exit_codes(capsys: pytest.CaptureFixture[str]) -> None:
    code, out, _ = _run(capsys, "inspect", "--help")
    assert code == 0
    for word in (
        "--csv",
        "--overwrite",
        "--no-recursive",
        "--summary-only",
        "exit codes",
        "130",
        "141",
    ):
        assert word in out


def test_python_dash_m_runs_main(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["anima-merger", "--version"])
    with pytest.raises(SystemExit) as raised:
        runpy.run_module("anima_merger", run_name="__main__")
    assert raised.value.code == 0
    assert __version__ in capsys.readouterr().out


# --- the lines ---------------------------------------------------------------------------


def test_each_kind_gets_its_line(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_checkpoint(tmp_path / "ckpt.safetensors", blocks=28)
    write_lora(tmp_path / "lora.safetensors", blocks=28, modules="with_adaln", text_encoder=True)
    write_checkpoint(tmp_path / "big.safetensors", blocks=40)
    inspect_helpers.write_text_encoder(tmp_path / "te.safetensors")
    code, out, err = _run(capsys, "inspect", tmp_path)
    assert code == 0 and err == ""
    (ckpt,) = _lines_for(out, "ckpt.safetensors")
    assert ckpt.startswith("checkpoint-28") and "28 blocks" in ckpt
    (lora,) = _lines_for(out, "lora.safetensors")
    assert lora.startswith("kohya+adaln+te")
    assert "kohya, rank 2, scale " in lora and "adaLN, TE" in lora
    (big,) = _lines_for(out, "big.safetensors")
    assert big.startswith("checkpoint-40") and "40 blocks" in big
    (enc,) = _lines_for(out, "te.safetensors")
    assert enc.startswith("text-encoder-qwen3-0.6b")


def test_failures_print_their_message_on_the_next_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_lora(tmp_path / "toobig.safetensors", blocks=60)
    write_safetensors(
        tmp_path / "flux.safetensors",
        {
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight": ("F16", (2, 4)),
            "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight": ("F16", (4, 2)),
        },
    )
    write_raw(tmp_path / "junk.safetensors", b"not a model")
    code, out, _ = _run(capsys, "inspect", tmp_path)
    assert code == 0  # not-Anima and rejected files are results, not errors
    lines = out.splitlines()
    for name, group in (
        ("toobig", "unsupported-lora-unknown"),
        ("flux", "not-anima"),
        ("junk", "unreadable"),
    ):
        index = next(i for i, ln in enumerate(lines) if ln.endswith(f"{name}.safetensors"))
        assert lines[index].startswith(group)
        assert lines[index + 1].startswith("    ") and len(lines[index + 1].strip()) > 20


def test_a_metadata_alpha_that_differs_gets_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_lora(
        tmp_path / "a.safetensors", blocks=28, alpha=1.0, metadata={"ss_network_alpha": "16"}
    )
    write_lora(tmp_path / "b.safetensors", blocks=28, metadata={"ss_network_alpha": "lots"})
    write_lora(tmp_path / "c.safetensors", blocks=28)
    _, out, _ = _run(capsys, "inspect", tmp_path)
    warnings = [ln for ln in out.splitlines() if ln.startswith("    warning:")]
    assert len(warnings) == 2
    assert "alpha 16" in warnings[0] and "scale 0.5" in warnings[0]
    assert "could not be read" in warnings[1]


def test_the_summary_follows_the_lines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    write_lora(tmp_path / "b.safetensors", blocks=28)
    write_raw(tmp_path / "old.ckpt", b"pickle")
    _, out, _ = _run(capsys, "inspect", tmp_path)
    assert out.index("a.safetensors") < out.index("Summary: 2 files inspected")
    assert "Ignored pickle files: 1" in out


def test_summary_only_prints_just_the_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    write_raw(tmp_path / "junk.safetensors", b"x")
    code, out, _ = _run(capsys, "inspect", tmp_path, "--summary-only")
    assert code == 0
    assert out.startswith("Summary: 2 files inspected")
    assert "a.safetensors" not in out and "junk" not in out


def test_no_recursive_stays_in_the_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_checkpoint(tmp_path / "top.safetensors", blocks=28)
    _ckpt(tmp_path / "sub" / "deep.safetensors")
    _, out, _ = _run(capsys, "inspect", tmp_path, "--no-recursive")
    assert "top.safetensors" in out and "deep.safetensors" not in out
    _, out, _ = _run(capsys, "inspect", tmp_path)
    assert "deep.safetensors" in out


def test_a_single_file_can_be_given(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    code, out, _ = _run(capsys, "inspect", path)
    assert code == 0 and "Summary: 1 file inspected" in out


# --- CSV ---------------------------------------------------------------------------------


def test_csv_is_written_and_its_path_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    _ckpt(models / "a.safetensors")
    dest = tmp_path / "out.csv"
    code, out, _ = _run(capsys, "inspect", models, "--csv", dest)
    assert code == 0
    assert f"CSV written: {dest}" in out
    with dest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["kind"] for r in rows] == ["checkpoint"]


def test_an_existing_csv_is_refused_without_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    _ckpt(models / "a.safetensors")
    dest = tmp_path / "out.csv"
    dest.write_text("keep me", encoding="utf-8")
    code, out, err = _run(capsys, "inspect", models, "--csv", dest)
    assert code == 1
    assert err.startswith("anima-merger: error: ") and "already exists" in err
    assert dest.read_text(encoding="utf-8") == "keep me"
    assert "CSV written" not in out
    code, _, _ = _run(capsys, "inspect", models, "--csv", dest, "--overwrite")
    assert code == 0 and dest.read_text(encoding="utf-8").startswith("path,kind")


def test_overwrite_without_csv_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(capsys, "inspect", tmp_path, "--overwrite")
    assert code == 2 and out == ""
    assert "--overwrite" in err and "--csv" in err


def test_a_csv_destination_that_cannot_be_used_is_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _ckpt(tmp_path / "models" / "a.safetensors")
    code, _, err = _run(capsys, "inspect", tmp_path / "models", "--csv", tmp_path / "no" / "x.csv")
    assert code == 1 and err.startswith("anima-merger: error: ")
    assert "Traceback" not in err


# --- input errors ------------------------------------------------------------------------


def test_a_missing_path_is_exit_1_with_a_message_on_stderr(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = _run(capsys, "inspect", tmp_path / "missing")
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: ") and "does not exist" in err
    assert "Traceback" not in err


def test_a_wrong_file_type_is_exit_1(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    notes = write_raw(tmp_path / "notes.txt", b"x")
    code, _, err = _run(capsys, "inspect", notes)
    assert code == 1 and "notes.txt" in err


# --- terminal safety ---------------------------------------------------------------------


def test_control_characters_in_names_never_reach_the_terminal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    name = "evil\x1b[31m\nfake line.safetensors"
    write_checkpoint(tmp_path / name, blocks=28)
    code, out, err = _run(capsys, "inspect", tmp_path)
    assert code == 0
    assert "\x1b" not in out and "\x1b" not in err
    assert "evil\\x1b[31m\\x0afake line.safetensors" in out
    assert len(_lines_for(out, "fake line.safetensors")) == 1


def test_control_characters_in_an_error_message_are_escaped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = _run(capsys, "inspect", tmp_path / "gone\x1b[2J")
    assert code == 1 and "\x1b" not in err


# --- progress and cancel -----------------------------------------------------------------


def _two_files(tmp_path: Path) -> Path:
    tmp_path.mkdir(exist_ok=True)
    write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    write_checkpoint(tmp_path / "b.safetensors", blocks=28)
    return tmp_path


def test_progress_is_shown_on_stderr_only_on_a_terminal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _two_files(tmp_path)
    _, out, err = _run(capsys, "inspect", tmp_path)
    assert err == ""
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    _, out_tty, err_tty = _run(capsys, "inspect", tmp_path)
    assert out_tty == out
    assert "\r1/2" in err_tty and "\r2/2" in err_tty
    assert err_tty.endswith("\r\x1b[K")


def test_ctrl_c_cancels_with_130_and_no_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_args: object, progress: ProgressFn | None = None, **_kw: object) -> None:
        assert progress is not None
        progress(1, 2)
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "inspect_paths", interrupted)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    dest = tmp_path / "out.csv"
    code, out, err = _run(capsys, "inspect", tmp_path, "--csv", dest)
    assert code == 130 and out == ""
    assert "Inspection cancelled; no CSV was written." in err and err.endswith("\n")
    assert "Traceback" not in err
    assert not dest.exists() and not list(tmp_path.glob("*.partial"))


def test_ctrl_c_while_writing_the_csv_also_cancels(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(result: InspectResult, dest: object, *, overwrite: bool) -> Path:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "write_csv", interrupted)
    code, _, err = _run(capsys, "inspect", _two_files(tmp_path), "--csv", tmp_path / "x.csv")
    assert code == 130 and "Inspection cancelled" in err


def test_unexpected_errors_are_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object, **_kw: object) -> None:
        raise RuntimeError("bug")

    monkeypatch.setattr(cli_module, "inspect_paths", broken)
    with pytest.raises(RuntimeError, match="bug"):
        main(["inspect", str(tmp_path)])


def test_any_expected_failure_is_shown_as_a_message_with_exit_1(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_args: object, **_kw: object) -> None:
        raise AnimaMergerError("something is wrong. Do this")

    monkeypatch.setattr(cli_module, "inspect_paths", failing)
    code, _, err = _run(capsys, "inspect", tmp_path)
    assert code == 1
    assert "something is wrong. Do this" in err and "Traceback" not in err


def test_a_programming_error_still_propagates_from_inspect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_args: object, **_kw: object) -> None:
        raise KeyError("bug")

    monkeypatch.setattr(cli_module, "inspect_paths", broken)
    with pytest.raises(KeyError):
        main(["inspect", str(tmp_path)])


def test_an_empty_folder_prints_only_the_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, _ = _run(capsys, "inspect", tmp_path)
    assert code == 0
    assert out.startswith("Summary: no .safetensors files were found")


def test_ctrl_c_without_csv_does_not_talk_about_a_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_args: object, **_kw: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "inspect_paths", interrupted)
    code, _, err = _run(capsys, "inspect", tmp_path)
    assert code == 130 and err == "Inspection cancelled.\n"


def test_ctrl_c_while_printing_says_the_csv_was_already_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_args: object) -> list[str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "report_lines", interrupted)
    dest = tmp_path / "out.csv"
    code, _, err = _run(capsys, "inspect", _two_files(tmp_path / "m"), "--csv", dest)
    assert code == 130 and "Traceback" not in err
    assert err.startswith("Inspection cancelled; the CSV was already written: ")
    assert str(dest) in err and dest.exists()


def test_ctrl_c_while_printing_without_csv_is_plain_cancel(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*_args: object) -> list[str]:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli_module, "format_summary", interrupted)
    code, _, err = _run(capsys, "inspect", _two_files(tmp_path), "--summary-only")
    assert code == 130 and err == "Inspection cancelled.\n"


# --- early CSV check ---------------------------------------------------------------------


def _scan_must_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kw: object) -> None:
        raise AssertionError("the scan must not run")

    monkeypatch.setattr(cli_module, "inspect_paths", fail)


@pytest.mark.parametrize("problem", ["suffix", "folder", "exists"])
def test_a_bad_csv_destination_fails_before_anything_is_scanned(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    problem: str,
) -> None:
    _scan_must_not_run(monkeypatch)
    dest = {
        "suffix": tmp_path / "out.txt",
        "folder": tmp_path / "no" / "out.csv",
        "exists": tmp_path / "out.csv",
    }[problem]
    if problem == "exists":
        dest.write_text("keep")
    code, out, err = _run(capsys, "inspect", tmp_path, "--csv", dest)
    assert code == 1 and out == ""
    assert err.startswith("anima-merger: error: ")


def test_overwrite_lets_an_existing_csv_through_the_early_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    dest = tmp_path / "out.csv"
    dest.write_text("old")
    code, _, _ = _run(capsys, "inspect", _two_files(tmp_path / "m"), "--csv", dest, "--overwrite")
    assert code == 0 and dest.read_text().startswith("path,kind")


def test_a_file_name_that_is_not_utf8_does_not_break_the_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "m"
    models.mkdir()
    write_checkpoint(models / os.fsdecode(b"bad\xff.safetensors"), blocks=28)
    dest = tmp_path / "out.csv"
    code, out, err = _run(capsys, "inspect", models, "--csv", dest)
    assert code == 0 and "Traceback" not in err
    assert "bad\\xff.safetensors" in dest.read_text(encoding="utf-8")


# --- closed output pipe ------------------------------------------------------------------


@pytest.mark.parametrize("fail_on_write", [True, False])
def test_a_closed_output_pipe_ends_quietly_with_141(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fail_on_write: bool,
) -> None:
    redirected: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "dup2", lambda src, dst: redirected.append((src, dst)))
    monkeypatch.setattr(sys, "stdout", ClosedPipe(fail_on_write=fail_on_write))
    code = main(["inspect", str(_two_files(tmp_path))])
    assert code == 141
    assert capsys.readouterr().err == ""
    assert len(redirected) == 1 and redirected[0][1] == 1  # stdout now goes to devnull


def test_a_semantic_connector_checkpoint_prints_its_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shapes = tiny_shapes(52)
    add_connector(shapes)
    write_shapes(tmp_path / "v11.safetensors", shapes)
    code, out, _ = _run(capsys, "inspect", tmp_path)
    assert code == 0
    lines = out.splitlines()
    index = next(i for i, ln in enumerate(lines) if ln.endswith("v11.safetensors"))
    assert lines[index].startswith("checkpoint-52-semantic-connector")
    assert "Qwen3.5 4B" in lines[index + 1] and "never merged or remapped" in lines[index + 1]


def test_a_40_block_lora_is_listed_as_usable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_lora(tmp_path / "l40.safetensors", blocks=40)
    code, out, _ = _run(capsys, "inspect", tmp_path)
    assert code == 0
    (line,) = _lines_for(out, "l40.safetensors")
    assert line.startswith("kohya-40") and "at least 40 blocks" in line


def test_inspect_help_explains_the_generation_of_a_lora(
    capsys: pytest.CaptureFixture[str],
) -> None:
    _, out, _ = _run(capsys, "inspect", "--help")
    text = " ".join(out.split())
    assert "highest block" in text and "looks like a 28-block" in text
    assert "at least" in text
    assert "recognized but" not in text
