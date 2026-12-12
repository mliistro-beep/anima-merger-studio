"""The small parts of `generate`: the report of the script, the hashes, the memory plan."""

import hashlib
import io
from pathlib import Path

import pytest

from anima_merger import cli_generate_report
from anima_merger.cli_generate_hashes import file_hashes
from anima_merger.cli_generate_report import Reporter
from anima_merger.core.hashing import HashError
from anima_merger.preview.memory_plan import memory_plan, system_ram_mib
from anima_merger.preview.request import GenerationRequest, LoraUse
from anima_merger.preview.run_process import Info, ProfileTried, Saved, Step, Warn


class FakeTerminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def request(tmp_path: Path, loras: tuple[Path, ...] = (), **values: object) -> GenerationRequest:
    return GenerationRequest(
        checkpoint=tmp_path / "ck.safetensors",
        blocks=28,
        prompt="p",
        loras=tuple(LoraUse(path=path) for path in loras),
        **values,  # type: ignore[arg-type]
    )


def test_the_reporter_shows_infos_warnings_and_the_profile(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reporter = Reporter()

    for event in (Info("memory"), ProfileTried("standard"), Warn("slow"), Saved("/x.png")):
        reporter(event)

    assert capsys.readouterr().out.splitlines() == [
        "memory",
        "Memory profile in use: standard",
        "warning: slow",
    ]


def test_a_text_the_app_already_said_is_not_said_again(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reporter = Reporter(frozenset({"known", "info known"}))

    for event in (Warn("known"), Info("info known"), Warn("new"), Warn("new")):
        reporter(event)

    assert capsys.readouterr().out == "warning: new\n"


def test_unusual_characters_of_the_script_are_escaped(
    capsys: pytest.CaptureFixture[str],
) -> None:
    Reporter()(Warn("bad \x1b[31m text"))

    assert capsys.readouterr().out == "warning: bad \\x1b[31m text\n"


def test_steps_are_not_shown_off_a_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    reporter = Reporter()

    reporter(Step(1, 30))
    reporter.finish()

    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


def test_steps_are_shown_in_place_on_one_line_of_a_terminal_and_cleared_before_a_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal = FakeTerminal()
    monkeypatch.setattr("sys.stderr", terminal)
    monkeypatch.setattr("sys.stdout", io.StringIO())
    reporter = Reporter()

    reporter(Step(1, 30))
    reporter(Step(2, 30))
    reporter(Warn("careful"))
    reporter.finish()

    assert terminal.getvalue() == "\rstep 1/30\rstep 2/30\r\x1b[K"


def test_finishing_twice_clears_the_line_once(monkeypatch: pytest.MonkeyPatch) -> None:
    terminal = FakeTerminal()
    monkeypatch.setattr("sys.stderr", terminal)
    reporter = Reporter()
    reporter(Step(1, 2))

    reporter.finish()
    reporter.finish()

    assert terminal.getvalue().count("\x1b[K") == 1
    assert cli_generate_report.PHASE == "step"


def test_the_hashes_are_by_file_name_and_each_file_once(tmp_path: Path) -> None:
    (tmp_path / "ck.safetensors").write_bytes(b"checkpoint")
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"lora")

    hashes = file_hashes(request(tmp_path, (lora, lora)))

    assert hashes == {
        "ck.safetensors": hashlib.sha256(b"checkpoint").hexdigest(),
        "a.safetensors": hashlib.sha256(b"lora").hexdigest(),
    }


def test_the_byte_progress_is_shown_on_a_terminal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "ck.safetensors").write_bytes(b"x" * 10)
    terminal = FakeTerminal()
    monkeypatch.setattr("sys.stderr", terminal)

    file_hashes(request(tmp_path))

    assert "Hashing MB 0/0" in terminal.getvalue()
    assert terminal.getvalue().endswith("\x1b[K")


def test_a_file_that_disappears_is_an_error_before_anything_starts(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):  # not the text: it follows the language of the system
        file_hashes(request(tmp_path))


def test_a_file_that_cannot_be_read_is_a_hash_error(tmp_path: Path) -> None:
    (tmp_path / "ck.safetensors").mkdir()

    with pytest.raises((HashError, OSError)):
        file_hashes(request(tmp_path))


def test_the_available_ram_is_read_from_meminfo(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 1 kB\nMemAvailable:    8388608 kB\n")

    assert system_ram_mib(meminfo) == 8192


@pytest.mark.parametrize("content", [b"MemTotal: 1 kB\n", b"\xff\xfe"])
def test_ram_that_cannot_be_read_is_not_known(tmp_path: Path, content: bytes) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_bytes(content)

    assert system_ram_mib(meminfo) is None


def test_a_missing_meminfo_is_not_known(tmp_path: Path) -> None:
    assert system_ram_mib(tmp_path / "none") is None


def test_the_plan_chooses_the_first_profile_that_fits_and_names_the_estimate(
    tmp_path: Path,
) -> None:
    plan = memory_plan(request(tmp_path), 11000, 16000)

    assert plan.profile is not None and plan.profile.name == "standard"
    assert plan.need is not None and (plan.need.vram_mib, plan.need.ram_mib) == (5300, 4150)
    assert plan.problem is None


def test_a_larger_image_needs_a_lighter_profile(tmp_path: Path) -> None:
    plan = memory_plan(request(tmp_path, width=2048, height=2048), 11000, 16000)

    assert plan.profile is not None and plan.profile.name != "standard"


def test_nothing_fits_says_which_memory_and_what_to_close(tmp_path: Path) -> None:
    gpu = memory_plan(request(tmp_path), 500, 16000)
    ram = memory_plan(request(tmp_path), 11000, 500)

    assert gpu.profile is None and gpu.problem is not None
    assert "Not enough free GPU memory" in gpu.problem and "Krita" in gpu.problem
    assert ram.problem is not None and "Not enough free system RAM" in ram.problem
    assert "Krita" not in ram.problem
