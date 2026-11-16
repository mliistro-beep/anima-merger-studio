"""`anima-merger gui`, and `anima-merger` alone: when the window opens and when the help shows."""

import argparse
import sys
from collections.abc import Callable

import pytest

from anima_merger import cli
from anima_merger.cli import main


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[argparse.Namespace]:
    """Replace the lazy runner of `gui`: it records the call and never opens a window."""
    calls: list[argparse.Namespace] = []

    def fake(command: str) -> Callable[[argparse.Namespace], int] | None:
        assert command == "gui"

        def run(args: argparse.Namespace) -> int:
            calls.append(args)
            return 0

        return run

    monkeypatch.setattr(cli, "_lazy_runner", fake)
    return calls


def test_the_gui_command_opens_the_window(started: list[argparse.Namespace]) -> None:
    assert main(["gui"]) == 0

    assert [call.command for call in started] == ["gui"]


def test_the_gui_command_is_listed_in_the_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0

    assert "gui" in capsys.readouterr().out


def test_the_gui_command_takes_no_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["gui", "extra"]) == 2
    assert "unrecognized arguments" in capsys.readouterr().err


def test_no_arguments_with_a_display_open_the_window(
    started: list[argparse.Namespace], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["anima-merger"])
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("DISPLAY", ":0")

    assert main() == 0

    assert len(started) == 1


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_no_arguments_on_other_systems_always_open_the_window(
    started: list[argparse.Namespace], monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["anima-merger"])
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)

    assert main() == 0

    assert len(started) == 1


def test_no_arguments_without_a_display_print_the_help(
    started: list[argparse.Namespace],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["anima-merger"])
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)

    assert main() == 2

    assert started == []
    assert "usage: anima-merger" in capsys.readouterr().out


def test_an_explicit_empty_list_still_prints_the_help(
    started: list[argparse.Namespace],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DISPLAY", ":0")

    assert main([]) == 2

    assert started == []
    assert "usage: anima-merger" in capsys.readouterr().out


def test_options_alone_do_not_open_the_window(
    started: list[argparse.Namespace], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["anima-merger", "--events"])
    monkeypatch.setenv("DISPLAY", ":0")

    assert main() == 2

    assert started == []


def test_the_command_starts_the_gui_of_main_py(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("PySide6")
    import anima_merger.main as gui_main

    seen: list[str] = []

    def fake_start() -> int:
        seen.append("started")
        return 0

    monkeypatch.setattr(gui_main, "start_gui", fake_start)

    assert main(["gui"]) == 0
    assert seen == ["started"]


def test_a_qt_platform_chosen_by_hand_opens_the_window(
    started: list[argparse.Namespace], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sys, "argv", ["anima-merger"])
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")

    assert main() == 0

    assert len(started) == 1
