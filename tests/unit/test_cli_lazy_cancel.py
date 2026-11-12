"""Ctrl+C while a command's module (and torch) is still being imported."""

from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli import main


def _interrupted_import(name: str) -> object:
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    "argv",
    [
        ["merge", "a", "b", "--out", "o.safetensors", "--weights", "global=1"],
        ["convert", "a", "--out", "o.safetensors", "--prefix", "net."],
        ["remap", "a", "--out", "o.safetensors", "--blocks", "40"],
        ["lora-merge", "--out", "o.safetensors", "--lora", "a"],
        ["lora-resize", "a", "--out", "o.safetensors", "--rank", "8"],
        ["extract", "--base", "a", "--tuned", "b", "--out", "o.safetensors"],
        ["recipe", "a"],
        ["blockmap", "a"],
        ["compat", "--lora", "a", "--lora", "b"],
        ["analyze", "a"],
    ],
)
def test_ctrl_c_while_importing_a_command_is_exit_130_with_a_plain_message(
    argv: list[str],
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli, "import_module", _interrupted_import)
    monkeypatch.chdir(tmp_path)
    assert main(argv) == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Cancelled; nothing was written" in captured.err
    assert "Traceback" not in captured.err
    assert list(tmp_path.iterdir()) == []
