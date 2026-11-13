"""`compat --epochs`: the usage rules (exit code 2) and how the options are attached."""

import argparse
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_compat_epochs_args import (
    EPOCH_FOLDER_LIMIT,
    EPOCHS_MAX,
    EPOCHS_MIN,
    _is_missing,
)
from anima_merger.cli_lora_groups import EpochOptions
from anima_merger.core.compat_epochs_files import MAX_FOLDER_FILES
from anima_merger.core.compat_epochs_request import MAX_EPOCHS, MIN_EPOCHS
from tests.unit.compat_cli_helpers import run_compat


def _capture(monkeypatch: pytest.MonkeyPatch) -> list[argparse.Namespace]:
    seen: list[argparse.Namespace] = []

    def runner(args: argparse.Namespace) -> int:
        seen.append(args)
        return 0

    monkeypatch.setattr(cli, "_lazy_runner", lambda command: runner)
    return seen


def _files(folder: Path, count: int) -> list[Path]:
    """`count` epoch files that exist (the usage check looks at the paths, not inside)."""
    folder.mkdir(exist_ok=True)
    paths = [folder / f"e{n}.safetensors" for n in range(count)]
    for path in paths:
        path.write_bytes(b"")
    return paths


def _usage_error(err: str, message: str) -> None:
    assert err.rstrip("\n").endswith(f"error: {message}"), err


def test_the_limits_written_for_the_parser_are_those_of_the_core() -> None:
    assert (EPOCHS_MIN, EPOCHS_MAX) == (MIN_EPOCHS, MAX_EPOCHS) == (2, 30)
    assert EPOCH_FOLDER_LIMIT == MAX_FOLDER_FILES == 200


def test_epochs_and_lora_together_are_refused_with_the_reason(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = run_compat(capsys, "--epochs", "a", "b", "--lora", "c")
    assert (code, out) == (2, "")
    _usage_error(
        err,
        "--epochs and --lora cannot be used together: --lora checks 2 to 8 different LoRAs "
        "against each other, while --epochs compares the epochs of one LoRA with each other. "
        "Use one or the other",
    )


def test_lora_before_epochs_is_refused_too(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run_compat(capsys, "--lora", "c", "--epochs", "a", "b")
    assert code == 2 and "--epochs and --lora cannot be used together" in err


def test_all_pairs_with_epochs_is_refused_with_what_to_do(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = run_compat(capsys, "--epochs", "a", "b", "--all-pairs")
    assert (code, out) == (2, "")
    _usage_error(
        err,
        "--all-pairs does not apply to --epochs: the epochs are compared with the previous "
        "and with the final epoch, not in pairs. Remove --all-pairs",
    )


def test_one_file_is_refused_and_says_what_to_give_instead(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (one,) = _files(tmp_path, 1)
    code, out, err = run_compat(capsys, "--epochs", one)
    assert (code, out) == (2, "")
    _usage_error(
        err,
        "--epochs was given one file, but an epoch comparison needs at least 2 epochs. Give "
        "the folder that holds the epochs of the training, or 2 to 30 epoch files",
    )


def test_two_folders_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "one").mkdir()
    (tmp_path / "two").mkdir()
    code, out, err = run_compat(capsys, "--epochs", tmp_path / "one", tmp_path / "two")
    assert (code, out) == (2, "")
    _usage_error(
        err,
        "--epochs was given 2 folders, but it takes one folder or the epoch files themselves. "
        "Give one folder that holds the epochs of one training, or give the files",
    )


def test_a_folder_mixed_with_files_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "dir").mkdir()
    (tmp_path / "f.safetensors").write_bytes(b"")
    code, out, err = run_compat(capsys, "--epochs", tmp_path / "dir", tmp_path / "f.safetensors")
    assert (code, out) == (2, "")
    _usage_error(
        err,
        "--epochs was given a folder together with files. Give either one folder that holds "
        "the epochs, or the epoch files themselves, not both",
    )


def test_more_than_30_files_are_refused(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, out, err = run_compat(capsys, "--epochs", *_files(tmp_path, 31))
    assert (code, out) == (2, "")
    _usage_error(
        err,
        "--epochs was given 31 files, but an epoch comparison takes at most 30. Give fewer "
        "files (every second or third epoch is enough to see the trend)",
    )


@pytest.mark.parametrize("count", [2, 30])
def test_two_to_thirty_files_pass_the_usage_check(
    count: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    seen = _capture(monkeypatch)
    files = _files(tmp_path, count)
    code, _, _ = run_compat(capsys, "--epochs", *files)
    assert code == 0 and seen[0].epochs == files and seen[0].lora_groups == ()


def test_one_folder_passes_the_usage_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _capture(monkeypatch)
    code, _, _ = run_compat(capsys, "--epochs", tmp_path)
    assert code == 0 and seen[0].epochs == [tmp_path]


def test_the_options_given_once_apply_to_every_epoch_before_or_after_the_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _capture(monkeypatch)
    a, b = _files(tmp_path, 2)
    code, _, _ = run_compat(
        capsys, "--strength", "0.5", "--epochs", a, b, "--weights", "global=0.5",
        "--source-blocks", "28",
    )  # fmt: skip
    assert code == 0
    assert seen[0].epoch_options == EpochOptions(0.5, "global=0.5", 28)


def test_without_options_nothing_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _capture(monkeypatch)
    a, b = _files(tmp_path, 2)
    run_compat(capsys, "--epochs", a, b)
    assert seen[0].epoch_options == EpochOptions()


@pytest.mark.parametrize(
    ("option", "value"), [("--strength", "1"), ("--weights", "global=1"), ("--source-blocks", "28")]
)
def test_an_option_given_twice_is_refused(
    option: str, value: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = _files(tmp_path, 2)
    code, out, err = run_compat(capsys, "--epochs", a, b, option, value, option, value)
    assert (code, out) == (2, "")
    _usage_error(
        err,
        f"{option} was given twice. With --epochs it applies to every epoch: give it once",
    )


@pytest.mark.parametrize("option", ["--strength", "--weights", "--source-blocks"])
def test_without_epochs_an_option_before_the_first_lora_is_still_refused(
    option: str, capsys: pytest.CaptureFixture[str]
) -> None:
    value = "28" if option == "--source-blocks" else "0.5"
    code, _, err = run_compat(capsys, option, value, "--lora", "a", "--lora", "b")
    assert code == 2
    assert f"{option} comes before any --lora, so it belongs to no LoRA" in err


@pytest.mark.parametrize(
    ("option", "value", "example"),
    [
        ("--strength", "1", "0.8"),
        ("--weights", "global=1", "global=0.5"),
        ("--source-blocks", "28", "28"),
    ],
)
def test_without_epochs_an_option_twice_before_any_lora_gets_the_lora_wording(
    option: str, value: str, example: str, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, option, value, option, value, "--lora", "a", "--lora", "b")
    assert (code, out) == (2, "")
    _usage_error(
        err,
        f"{option} comes before any --lora, so it belongs to no LoRA. Put {option} after the "
        f"--lora it belongs to, for example: --lora style.safetensors {option} {example}",
    )
    assert "epoch" not in err.rstrip("\n").rsplit("error:", 1)[1].lower()


def test_an_option_twice_after_a_lora_keeps_its_own_wording(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = run_compat(
        capsys, "--lora", "a", "--strength", "1", "--strength", "2", "--lora", "b"
    )
    assert code == 2 and "--strength was given twice for the LoRA 'a'" in err


def test_a_missing_path_alone_is_named_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", tmp_path / "nonexist")
    assert (code, out) == (2, "")
    _usage_error(
        err,
        f"'{tmp_path / 'nonexist'}' was not found. Check the path: --epochs takes one folder "
        "that holds the epochs, or 2 to 30 epoch files",
    )


def test_a_missing_path_next_to_a_folder_is_named_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, out, err = run_compat(capsys, "--epochs", tmp_path, tmp_path / "nonexist")
    assert (code, out) == (2, "")
    _usage_error(
        err,
        f"'{tmp_path / 'nonexist'}' was not found. Check the path: --epochs takes one folder "
        "that holds the epochs, or 2 to 30 epoch files",
    )


def test_a_missing_path_among_files_is_exit_two_not_a_read_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    a, b = _files(tmp_path, 2)
    code, out, err = run_compat(capsys, "--epochs", a, tmp_path / "gone.safetensors", b)
    assert (code, out) == (2, "")
    _usage_error(
        err,
        f"'{tmp_path / 'gone.safetensors'}' was not found. Check the path: --epochs takes one "
        "folder that holds the epochs, or 2 to 30 epoch files",
    )


def test_several_missing_paths_are_all_named_up_to_three(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (a,) = _files(tmp_path, 1)
    missing = [tmp_path / f"m{n}.safetensors" for n in range(5)]
    code, _, err = run_compat(capsys, "--epochs", a, *missing)
    shown = ", ".join(f"'{path}'" for path in missing[:3])
    assert code == 2
    _usage_error(
        err,
        f"{shown} and 2 more were not found. Check the paths: --epochs takes one folder that "
        "holds the epochs, or 2 to 30 epoch files",
    )


def test_two_missing_paths_use_the_plural_without_a_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    one, two = tmp_path / "m1", tmp_path / "m2"
    code, _, err = run_compat(capsys, "--epochs", one, two)
    assert code == 2
    _usage_error(
        err,
        f"'{one}', '{two}' were not found. Check the paths: --epochs takes one folder that "
        "holds the epochs, or 2 to 30 epoch files",
    )


def test_a_missing_path_name_is_shown_without_raw_control_characters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, _, err = run_compat(capsys, "--epochs", tmp_path / "gone\x1b\u202e\n.safetensors")
    assert code == 2
    assert "\x1b" not in err.replace("\\x1b", "") and "\u202e" not in err.replace("\\u202e", "")
    assert "gone\\x1b\\u202e\\x0a.safetensors" in err


def test_a_path_below_a_file_is_missing_and_a_path_that_cannot_be_looked_at_is_not_said_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (one,) = _files(tmp_path, 1)
    assert _is_missing(one / "below") is True  # NotADirectoryError
    assert _is_missing(one) is False

    def denied(self: Path, **kwargs: object) -> object:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "stat", denied)
    assert _is_missing(one) is False  # left to the reading, which says "permission denied"
