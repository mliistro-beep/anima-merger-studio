"""The command line of `compat`: the usage rules (exit code 2) and the parsed groups."""

import argparse
import re
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_lora_groups import COMPAT_LORA_LIMIT, COMPAT_TEXTS
from anima_merger.core.compat_request import MAX_COMPAT_LORAS
from tests.unit.compat_cli_helpers import run_compat


def _remember(seen: list[argparse.Namespace], args: argparse.Namespace) -> int:
    seen.append(args)
    return 0


def test_the_limit_written_for_the_parser_is_the_one_of_the_core() -> None:
    assert COMPAT_LORA_LIMIT == MAX_COMPAT_LORAS == COMPAT_TEXTS.limit


def test_one_lora_is_a_usage_error_that_says_to_add_another(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, out, err = run_compat(capsys, "--lora", "a.safetensors")
    assert (code, out) == (2, "")
    assert "compares LoRAs with each other" in err
    assert "--lora FILE" in err and "at least 2" in err


def test_no_lora_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    code, _, err = run_compat(capsys)
    assert code == 2
    assert "compares LoRAs with each other" in err and "at least 2 LoRAs" in err


def test_nine_loras_are_a_usage_error_that_says_to_check_smaller_groups(
    capsys: pytest.CaptureFixture[str],
) -> None:
    argv: list[str] = []
    for n in range(9):
        argv += ["--lora", f"l{n}.safetensors"]
    code, out, err = run_compat(capsys, *argv)
    assert (code, out) == (2, "")
    assert "9 LoRAs were given, but a compatibility check takes at most 8" in err
    assert "Check them in smaller groups" in err


def test_eight_loras_pass_the_usage_check(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[argparse.Namespace] = []
    monkeypatch.setattr(cli, "_lazy_runner", lambda command: lambda args: _remember(seen, args))
    argv: list[str] = []
    for n in range(8):
        argv += ["--lora", f"l{n}.safetensors"]
    code, _, _ = run_compat(capsys, *argv)
    assert code == 0 and len(seen[0].lora_groups) == 8


@pytest.mark.parametrize("option", ["--strength", "--weights", "--source-blocks"])
def test_a_per_lora_option_before_the_first_lora_is_a_usage_error(
    option: str, capsys: pytest.CaptureFixture[str]
) -> None:
    value = "28" if option == "--source-blocks" else "0.5"
    code, _, err = run_compat(capsys, option, value, "--lora", "a", "--lora", "b")
    assert code == 2
    assert f"{option} comes before any --lora" in err


def test_an_option_given_twice_for_one_lora_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code, _, err = run_compat(
        capsys, "--lora", "a", "--strength", "1", "--strength", "2", "--lora", "b"
    )
    assert code == 2 and "was given twice for the LoRA 'a'" in err


def test_the_options_belong_to_the_lora_before_them(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[argparse.Namespace] = []
    monkeypatch.setattr(cli, "_lazy_runner", lambda command: lambda args: _remember(seen, args))
    code, _, _ = run_compat(
        capsys,
        "--lora", "a", "--strength", "0.4", "--weights", "global=0.5", "--source-blocks", "28",
        "--lora", "b", "--base", "ckpt", "--all-pairs", "--json", "r.json", "--csv", "r.csv",
    )  # fmt: skip
    assert code == 0
    args = seen[0]
    first, second = args.lora_groups
    assert (first.strength, first.weights, first.source_blocks) == (0.4, "global=0.5", 28)
    assert (second.strength, second.weights, second.source_blocks) == (None, None, None)
    assert args.base == Path("ckpt") and args.all_pairs is True
    assert (args.json, args.csv) == (Path("r.json"), Path("r.csv"))


def test_the_command_is_listed_in_the_help_of_the_program(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--help"]) == 0
    assert re.search(r"\bcompat\b", capsys.readouterr().out)
