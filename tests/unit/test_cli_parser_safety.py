"""Usage errors quote the user's text: it must be shown escaped, and abbreviations are refused."""

from pathlib import Path

import pytest

from anima_merger.cli import main


@pytest.mark.parametrize(
    "argv",
    [
        ["recipe", "a.safetensors", "extra\x1b[31m"],
        ["inspect", "a", "--bogus\x1b]0;title\x07"],
        ["merge", "a", "b", "--out", "o", "--weights", "g", "--nope‮"],
        ["convert", "a", "--out", "o", "--prefix", "net.", "--zzz\x1b[2J"],
    ],
)
def test_a_usage_error_never_prints_raw_control_or_bidi_characters(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert not any(ord(ch) < 32 and ch != "\n" for ch in err)
    assert "‮" not in err and "\x1b" not in err
    assert "\\x1b" in err or "\\u202e" in err


@pytest.mark.parametrize(
    "argv",
    [
        ["merge", "a", "b", "--out", "o", "--weight", "global=1"],
        ["merge", "a", "b", "--out", "o", "--weights", "global=1", "--chec"],
        ["inspect", "x", "--summary"],
        ["blockmap", "x", "--no-rec"],
        ["convert", "a", "--out", "o", "--prec", "bf16"],
        ["remap", "a", "--out", "o", "--block", "40"],
    ],
)
def test_abbreviated_options_are_a_usage_error(
    argv: list[str], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(argv) == 2
    err = capsys.readouterr().err
    # a required option that was only abbreviated is reported as missing, which is as good
    assert "unrecognized arguments" in err or "required" in err or "one of the arguments" in err
