"""The free memory of a graphics card, from nvidia-smi."""

import subprocess
from typing import Any

import pytest

from anima_merger.preview.gpu_memory import NVIDIA_SMI_FREE, free_gpu_mib, parse_free_memory


def runner(stdout: str = "", code: int = 0, error: Exception | None = None) -> Any:
    calls: list[list[str]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if error is not None:
            raise error
        return subprocess.CompletedProcess(command, code, stdout, "")

    run.calls = calls  # type: ignore[attr-defined]
    return run


def found(name: str) -> str | None:
    return "/usr/bin/nvidia-smi"


def test_the_rows_become_free_mib_by_card() -> None:
    assert parse_free_memory("0, 11000\n1, 15000\n") == {0: 11000, 1: 15000}


@pytest.mark.parametrize("text", ["", "garbage", "x, 5", "0, [N/A]", "0", "², 1"])
def test_rows_that_cannot_be_read_are_left_out(text: str) -> None:
    assert parse_free_memory(text) == {}


def test_the_free_memory_of_the_first_card_is_asked_without_a_shell() -> None:
    run = runner("0, 11000\n1, 15000\n")

    assert free_gpu_mib(None, found, run) == 11000
    assert run.calls == [["/usr/bin/nvidia-smi", *NVIDIA_SMI_FREE[1:]]]


def test_the_card_of_the_settings_is_the_one_asked_about() -> None:
    assert free_gpu_mib(1, found, runner("0, 11000\n1, 15000\n")) == 15000


def test_a_card_that_is_not_listed_is_not_known() -> None:
    assert free_gpu_mib(5, found, runner("0, 11000\n")) is None


def test_no_nvidia_smi_is_not_known() -> None:
    assert free_gpu_mib(None, lambda name: None, runner()) is None


@pytest.mark.parametrize(
    "run",
    [runner(code=9), runner(error=OSError("x")), runner(error=subprocess.TimeoutExpired("x", 1))],
)
def test_an_nvidia_smi_that_fails_is_not_known(run: Any) -> None:
    assert free_gpu_mib(None, found, run) is None
