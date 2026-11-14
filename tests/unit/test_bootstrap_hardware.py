"""What the machine has for the previews: graphics cards, their memory, free disk space."""

import subprocess
from pathlib import Path
from typing import Any

import pytest

from anima_merger.bootstrap.hardware import (
    MIN_FREE_BYTES,
    MIN_VRAM_MIB,
    NVIDIA_SMI_COMMAND,
    NVIDIA_SMI_TIMEOUT_S,
    Gpu,
    Hardware,
    detect_gpus,
    detect_hardware,
    free_space,
    hardware_lines,
    hardware_problems,
    hardware_warnings,
    parse_nvidia_smi,
    platform_warnings,
)

RTX = Gpu(0, "NVIDIA GeForce RTX 3060", 12288)


def fake_run(stdout: str = "", code: int = 0, error: Exception | None = None) -> Any:
    calls: list[tuple[list[str], dict[str, Any]]] = []

    def run(command: list[str], **options: Any) -> subprocess.CompletedProcess[str]:
        calls.append((command, options))
        if error is not None:
            raise error
        return subprocess.CompletedProcess(command, code, stdout, "")

    run.calls = calls  # type: ignore[attr-defined]
    return run


def found(name: str) -> str | None:
    return "/usr/bin/nvidia-smi"


def test_the_rows_of_nvidia_smi_become_cards() -> None:
    text = "0, NVIDIA GeForce RTX 3060, 12288\n1, Tesla T4, 15360\n"
    assert parse_nvidia_smi(text) == (RTX, Gpu(1, "Tesla T4", 15360))


@pytest.mark.parametrize("text", ["", "garbage", "x, RTX, 12288", "\u00b2, RTX, 1", "0, , 12288"])
def test_rows_that_cannot_be_read_are_left_out(text: str) -> None:
    assert parse_nvidia_smi(text) == ()


def test_a_name_with_commas_is_kept_whole() -> None:
    assert parse_nvidia_smi("0, Quadro, the big one, 24576\n") == (
        Gpu(0, "Quadro, the big one", 24576),
    )


@pytest.mark.parametrize("memory", ["[N/A]", "lots", "-5", "\u00b2", "9" * 40])
def test_a_memory_that_is_not_a_plain_number_is_not_known(memory: str) -> None:
    # Whatever the driver prints, the card is still there and nothing fails.
    cards = parse_nvidia_smi(f"0, RTX, {memory}\n")
    assert cards == (Gpu(0, "RTX", None),)
    assert hardware_warnings(Hardware(cards, None)) == ()
    assert hardware_lines(Hardware(cards, None))[0] == "Graphics card: 0: RTX, memory not known"


def test_a_card_name_with_control_characters_is_made_safe() -> None:
    cards = parse_nvidia_smi("0, RTX \x1b[31m 3060, 12288\n")
    assert cards[0].name == "RTX <U+001B>[31m 3060"


def test_the_cards_are_asked_with_an_absolute_command_and_a_timeout() -> None:
    run = fake_run("0, NVIDIA GeForce RTX 3060, 12288\n")

    assert detect_gpus(found, run) == (RTX,)

    command, options = run.calls[0]
    assert command == ["/usr/bin/nvidia-smi", *NVIDIA_SMI_COMMAND[1:]]
    assert options["timeout"] == NVIDIA_SMI_TIMEOUT_S
    assert options.get("shell") is not True


def test_a_relative_nvidia_smi_from_the_path_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    run = fake_run("")
    detect_gpus(lambda name: "./nvidia-smi", run)
    assert run.calls[0][0][0] == str(tmp_path / "nvidia-smi")


@pytest.mark.parametrize(
    "run",
    [
        fake_run(code=9),
        fake_run(error=OSError("gone")),
        fake_run(error=subprocess.TimeoutExpired("nvidia-smi", 10)),
    ],
)
def test_a_failing_nvidia_smi_means_the_cards_are_not_known(run: Any) -> None:
    assert detect_gpus(found, run) is None


def test_without_nvidia_smi_the_cards_are_not_known() -> None:
    assert detect_gpus(lambda name: None, fake_run()) is None


def test_no_rows_means_no_card() -> None:
    assert detect_gpus(found, fake_run("")) == ()


def test_free_space_is_measured_on_the_nearest_folder_that_exists(tmp_path: Path) -> None:
    here = free_space(tmp_path)
    assert here is not None and here > 0
    deeper = free_space(tmp_path / "not" / "there" / "yet")
    assert deeper is not None and abs(deeper - here) < 10_000_000
    assert free_space(Path("/proc/nonexistent-root/data")) is not None  # measured on /proc


def test_free_space_that_cannot_be_measured_is_none(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(path: object) -> object:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("shutil.disk_usage", refuse)
    assert free_space(Path("/somewhere")) is None


def test_detect_hardware_puts_the_two_together(tmp_path: Path) -> None:
    hardware = detect_hardware(tmp_path, found, fake_run("0, NVIDIA GeForce RTX 3060, 12288\n"))
    assert hardware.gpus == (RTX,)
    assert hardware.free_bytes == free_space(tmp_path)


def test_too_little_space_stops_a_full_install() -> None:
    hardware = Hardware((RTX,), MIN_FREE_BYTES - 1)
    problems = hardware_problems(hardware, Path("/data"), big_install=True)
    assert len(problems) == 1
    assert "'/data'" in problems[0]
    assert "12.0 GB" in problems[0]
    assert "free" in problems[0]


def test_space_does_not_matter_for_a_small_install_or_when_unknown() -> None:
    assert hardware_problems(Hardware((RTX,), 1), Path("/data"), big_install=False) == ()
    assert hardware_problems(Hardware((RTX,), None), Path("/data"), big_install=True) == ()
    assert (
        hardware_problems(Hardware((RTX,), MIN_FREE_BYTES), Path("/data"), big_install=True) == ()
    )


def test_a_good_card_gives_no_warning() -> None:
    assert hardware_warnings(Hardware((RTX,), None)) == ()


@pytest.mark.parametrize("gpus", [None, ()])
def test_without_a_card_the_user_is_warned_before_the_download(gpus: Any) -> None:
    warnings = hardware_warnings(Hardware(gpus, None))
    assert len(warnings) == 1
    assert "No NVIDIA graphics card was found" in warnings[0]
    assert "only the previews need" in warnings[0]


def test_a_card_with_little_memory_is_a_warning() -> None:
    small = Gpu(0, "GTX 1650", MIN_VRAM_MIB - 1)
    warnings = hardware_warnings(Hardware((small,), None))
    assert len(warnings) == 1
    assert "GTX 1650" in warnings[0]
    assert "may not fit" in warnings[0]
    # One card that is large enough is enough.
    assert hardware_warnings(Hardware((small, RTX), None)) == ()


def test_the_lines_for_the_check() -> None:
    lines = hardware_lines(Hardware((RTX,), 378_000_000_000))
    assert lines == [
        "Graphics card: 0: NVIDIA GeForce RTX 3060, 12.0 GB of memory",
        "Free space:    378.0 GB",
    ]
    assert hardware_lines(Hardware(None, None)) == [
        "Graphics card: not known (nvidia-smi was not found or did not answer)",
        "Free space:    not known",
    ]
    assert hardware_lines(Hardware((), 1_500_000_000))[0] == "Graphics card: none found"


def test_only_linux_is_a_tested_system() -> None:
    assert platform_warnings("linux") == ()
    for name in ("win32", "darwin"):
        warnings = platform_warnings(name)
        assert len(warnings) == 1
        assert "has been tried only on Linux" in warnings[0]
