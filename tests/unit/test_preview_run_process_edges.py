"""The corners of stopping a child that a real POSIX process cannot reach: the Windows calls and
an interrupt that repeats while the killed child is reaped; and the published image whose
partial file cannot be compared with it."""

import os
import subprocess
from pathlib import Path

import pytest

from anima_merger import cli_generate_output
from anima_merger.preview import run_process
from anima_merger.preview.run_process import PopenChild


class _FakeProcess:
    """Enough of `subprocess.Popen` for `PopenChild.stop`; records what it was asked."""

    def __init__(self, interrupts_while_reaped: int = 0) -> None:
        self.pid = 4242
        self.stdout = None
        self.calls: list[str] = []
        self._interrupts = interrupts_while_reaped

    def terminate(self) -> None:
        self.calls.append("terminate")

    def kill(self) -> None:
        self.calls.append("kill")

    def wait(self, timeout: float | None = None) -> int:
        if timeout is not None:
            self.calls.append("wait-grace")
            raise subprocess.TimeoutExpired("child", timeout)
        if self._interrupts:
            self._interrupts -= 1
            self.calls.append("wait-interrupted")
            raise KeyboardInterrupt
        self.calls.append("wait")
        return -9


def _child(process: _FakeProcess) -> PopenChild:
    return PopenChild(process)  # type: ignore[arg-type]


def test_outside_posix_the_child_is_asked_to_end_then_killed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_process, "_POSIX", False)
    process = _FakeProcess()

    _child(process).stop(0.01)

    assert process.calls == ["terminate", "wait-grace", "kill", "wait"]


def test_an_interrupt_while_the_killed_child_is_reaped_waits_again_and_is_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(run_process, "_POSIX", False)
    process = _FakeProcess(interrupts_while_reaped=2)

    with pytest.raises(KeyboardInterrupt):
        _child(process).stop(0.01)

    assert process.calls[-3:] == ["wait-interrupted", "wait-interrupted", "wait"]


def test_an_image_whose_partial_cannot_be_compared_is_not_counted_as_this_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "image.png"
    output.write_bytes(b"png")
    (tmp_path / "image.png.partial").write_bytes(b"other")

    def unreadable(first: object, second: object) -> bool:
        raise OSError("cannot stat")

    monkeypatch.setattr(os.path, "samefile", unreadable)

    assert not cli_generate_output.published(output, saved=False, created=True)
