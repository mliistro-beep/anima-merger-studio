"""The guard and the progress of the operation commands."""

import os
import re
import shutil
import sys
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.cli_run import byte_progress, free_space, guarded, size_of
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeaderError, ScaledFp8File
from anima_merger.core.jobs import Cancelled
from tests.synthetic import write_checkpoint
from tests.unit.merge_helpers import ckpt


def test_guarded_returns_the_code_of_the_work_or_zero() -> None:
    assert guarded(lambda: None, cancelled="x") == 0
    assert guarded(lambda: 1, cancelled="x") == 1


def test_guarded_turns_expected_failures_into_exit_1_and_cancel_into_130(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def refuse() -> None:
        raise AnimaMergerError("bad value. Fix it")

    def missing() -> None:
        raise FileNotFoundError(2, "No such file", "x.safetensors")

    def stop() -> None:
        raise Cancelled

    assert guarded(refuse, cancelled="x") == 1
    assert guarded(missing, cancelled="x") == 1
    assert guarded(stop, cancelled="was cancelled") == 130
    err = capsys.readouterr().err
    assert "error: bad value. Fix it" in err and "x.safetensors" in err and "was cancelled" in err


def test_guarded_does_not_swallow_a_closed_pipe() -> None:
    def closed() -> None:
        raise BrokenPipeError(32, "Broken pipe")

    with pytest.raises(BrokenPipeError):
        guarded(closed, cancelled="x")


def test_a_bug_is_not_hidden_as_an_expected_failure() -> None:
    def bug() -> None:
        raise KeyError("bug")

    with pytest.raises(KeyError):
        guarded(bug, cancelled="x")


def test_size_of_a_file_that_is_gone_is_none(tmp_path: Path) -> None:
    assert size_of(tmp_path / "gone") is None
    assert size_of(write_checkpoint(tmp_path / "c.safetensors", blocks=28)) > 0  # type: ignore[operator]


def test_byte_progress_shows_megabytes_in_place_and_nothing_off_a_terminal(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert byte_progress(sys.stderr, "merge") is None  # not a terminal
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    show = byte_progress(sys.stderr, "merge")
    assert show is not None
    show(3_000_000, 9_000_000)
    assert capsys.readouterr().err == "\rmerge MB 3/9"


def test_a_merge_on_a_terminal_shows_megabyte_progress_and_clears_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = ckpt(tmp_path, "a.safetensors", seed=1), ckpt(tmp_path, "b.safetensors", seed=2)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: True)
    code = main(["merge", str(a), str(b), "--out", str(tmp_path / "o.safetensors"),
                 "--weights", "global=0.5"])  # fmt: skip
    err = capsys.readouterr().err
    assert code == 0
    assert re.search(r"\rmerge MB \d+/\d+", err) and err.endswith("\r\x1b[K")


def _error_of(exc: Exception, capsys: pytest.CaptureFixture[str]) -> str:
    def fail() -> None:
        raise exc

    assert guarded(fail, cancelled="x") == 1
    return capsys.readouterr().err


def test_a_missing_file_is_a_plain_sentence_with_what_to_do(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _error_of(FileNotFoundError(2, "No such file or directory", "/m/x.safetensors"), capsys)
    assert "[Errno" not in err and "x.safetensors" in err
    assert "was not found" in err and "Check the path" in err


def test_permission_and_folder_errors_are_plain_sentences_with_what_to_do(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _error_of(PermissionError(13, "Permission denied", "/m/x.safetensors"), capsys)
    assert "[Errno" not in err and "permission" in err.lower() and "x.safetensors" in err
    assert "Check who may read" in err
    err = _error_of(IsADirectoryError(21, "Is a directory", "/m/folder"), capsys)
    assert "[Errno" not in err and "is a folder" in err and "Give the path of a" in err


def test_any_other_os_error_names_the_file_and_the_reason_without_the_errno_tuple(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _error_of(OSError(5, "Input/output error", "/m/x.safetensors"), capsys)
    assert "[Errno" not in err and "x.safetensors" in err and "Input/output error" in err
    err = _error_of(OSError("odd"), capsys)
    assert "odd" in err and "[Errno" not in err


def test_a_header_error_says_that_only_safetensors_files_are_read(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _error_of(SafetensorsHeaderError("'x': the file is shorter than 8 bytes"), capsys)
    assert "shorter than 8 bytes" in err
    assert "Only .safetensors files are read" in err
    assert ".ckpt, .pt and .bin files are never loaded" in err


def test_the_commands_show_the_plain_messages_for_real_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    junk = tmp_path / "junk.safetensors"
    junk.write_bytes(b"abc")
    code = main(["recipe", str(junk)])
    err = capsys.readouterr().err
    assert code == 1 and "Only .safetensors files are read" in err
    assert main(["recipe", str(tmp_path / "gone.safetensors")]) == 1
    assert "was not found" in capsys.readouterr().err
    assert main(["recipe", str(tmp_path)]) == 1  # a folder
    assert "[Errno" not in capsys.readouterr().err


def test_a_scaled_fp8_error_keeps_its_own_advice_without_the_generic_hint(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = _error_of(
        ScaledFp8File(Path("x.safetensors"), "a ComfyUI fp8 scaled file. Use the unscaled file"),
        capsys,
    )
    assert "fp8 scaled" in err and "Use the unscaled file" in err
    assert "Only .safetensors files are read" not in err


def test_free_space_gives_the_device_and_the_free_bytes_of_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10, 9, 1))
    assert free_space(tmp_path) == (tmp_path.stat().st_dev, 1)


def _not_regular_text(path: object) -> str:
    return (
        f"anima-merger: error: {str(path)!r}: not a regular file (a folder, a device or a pipe). "
        "Give the path of a .safetensors file\n"
    )


def test_a_pipe_a_device_and_a_folder_are_said_not_to_be_regular_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fifo = tmp_path / "pipe.safetensors"
    os.mkfifo(fifo)
    for path in (fifo, tmp_path, Path("/dev/null")):
        assert main(["recipe", str(path)]) == 1
        err = capsys.readouterr().err
        assert err == _not_regular_text(path)
        assert "Only .safetensors files are read" not in err
