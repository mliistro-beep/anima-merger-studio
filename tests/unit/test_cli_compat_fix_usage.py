"""The command line of `compat-fix`: the defaults and the usage errors (exit code 2)."""

import math
import sys
from pathlib import Path
from typing import get_args

import pytest

from anima_merger import cli, cli_compat_fix_parser
from anima_merger.cli_compat_fix_parser import FIX_METADATA_MODES, parse_block_list
from anima_merger.core.compat_fix_request import ALL_DIRECTIONS, INPUT_SIDE, OUTPUT_SIDE, Side
from anima_merger.core.compat_fix_thresholds import FULL_AMOUNT, MAX_FIX_RANK
from anima_merger.core.lora_merge_request import MetadataMode

REQUIRED = ["--keep", "a.safetensors", "--fix", "b.safetensors", "--out", "o.safetensors"]


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert cli.main(["compat-fix", *argv]) == 2
    return capsys.readouterr().err


def test_the_defaults_are_those_of_the_core() -> None:
    args = cli._parse(["compat-fix", *REQUIRED])
    assert (args.keep, args.fix, args.out) == (
        Path("a.safetensors"),
        Path("b.safetensors"),
        Path("o.safetensors"),
    )
    assert args.side == OUTPUT_SIDE and args.amount == FULL_AMOUNT
    assert args.directions == ALL_DIRECTIONS and args.blocks is None
    assert (args.precision, args.metadata) == ("keep", "first")
    assert not (args.no_hash or args.check)
    assert (args.keep_source_blocks, args.fix_source_blocks, args.json) == (None, None, None)


def test_every_option_is_read() -> None:
    args = cli._parse(
        [
            "compat-fix", *REQUIRED, "--side", "input", "--amount", "0.33", "--directions", "4",
            "--blocks", "0-2,7", "--precision", "bf16", "--metadata", "all", "--no-hash",
            "--keep-source-blocks", "40", "--fix-source-blocks", "28", "--check", "--json",
            "r.json",
        ]
    )  # fmt: skip
    assert args.side == INPUT_SIDE and args.amount == 0.33 and args.directions == 4
    assert args.blocks == frozenset({0, 1, 2, 7}) and args.precision == "bf16"
    assert args.metadata == "all" and args.no_hash and args.check
    assert (args.keep_source_blocks, args.fix_source_blocks) == (40, 28)
    assert args.json == Path("r.json")


def test_the_metadata_modes_are_those_of_the_core() -> None:
    assert set(FIX_METADATA_MODES) == {mode.value for mode in MetadataMode}


def test_the_sides_and_the_word_for_every_direction_are_those_of_the_core() -> None:
    assert cli_compat_fix_parser.SIDES == (OUTPUT_SIDE, INPUT_SIDE)
    assert set(cli_compat_fix_parser.SIDES) == set(get_args(Side))
    assert cli_compat_fix_parser.ALL_DIRECTIONS == ALL_DIRECTIONS


@pytest.mark.parametrize("missing", ["--keep", "--fix", "--out"])
def test_keep_fix_and_out_are_required(capsys: pytest.CaptureFixture[str], missing: str) -> None:
    argv = list(REQUIRED)
    at = argv.index(missing)
    del argv[at : at + 2]
    assert missing in usage_error(capsys, *argv)


@pytest.mark.parametrize("text", ["-0.1", "1.5", "nan", "inf", "x", "", "\uff11", "0.\uff15"])
def test_a_bad_amount_says_what_to_use(capsys: pytest.CaptureFixture[str], text: str) -> None:
    err = usage_error(capsys, *REQUIRED, "--amount", text)
    assert "--amount" in err and "from 0 to 1" in err and "Use 1 to remove all" in err


@pytest.mark.parametrize("text", ["0", "-2", "x", "1.5", str(MAX_FIX_RANK + 1), "ALL"])
def test_bad_directions_say_what_to_use(capsys: pytest.CaptureFixture[str], text: str) -> None:
    err = usage_error(capsys, *REQUIRED, "--directions", text)
    assert "--directions" in err and "all" in err and f"{MAX_FIX_RANK}" in err


@pytest.mark.parametrize("text", ["-0", "-0.0", "0"])
def test_an_amount_of_zero_is_a_plain_zero_never_minus_zero(text: str) -> None:
    amount = cli._parse(["compat-fix", *REQUIRED, "--amount", text]).amount
    assert amount == 0.0 and math.copysign(1.0, amount) == 1.0


HUGE = "9" * 6000


@pytest.mark.parametrize(
    ("option", "words"),
    [
        ("--amount", "from 0 to 1"),
        ("--directions", "'all' or a whole number"),
        ("--blocks", "0-13,20"),
    ],
)
def test_a_huge_value_gets_the_same_message_with_a_shortened_echo(
    capsys: pytest.CaptureFixture[str], option: str, words: str
) -> None:
    err = usage_error(capsys, *REQUIRED, option, HUGE)
    assert option in err and words in err
    assert HUGE not in err and len(err) < 1500
    assert "Exceeds the limit" not in err


@pytest.mark.parametrize("option", ["--amount", "--directions", "--blocks"])
def test_a_long_value_is_shortened_in_the_error(
    capsys: pytest.CaptureFixture[str], option: str
) -> None:
    value = "x" * 500
    err = usage_error(capsys, *REQUIRED, option, value)
    assert value not in err and "..." in err


def test_a_bad_side_precision_or_metadata_lists_the_choices(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "output, input" in usage_error(capsys, *REQUIRED, "--side", "left").replace("'", "")
    assert "keep" in usage_error(capsys, *REQUIRED, "--precision", "fp8")
    assert "first" in usage_error(capsys, *REQUIRED, "--metadata", "none")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("3", {3}),
        ("0-13", set(range(14))),
        ("0-2,7, 9-9", {0, 1, 2, 7, 9}),
        ("5,5,4-6", {4, 5, 6}),
    ],
)
def test_the_block_list_takes_numbers_and_inclusive_ranges(text: str, expected: set[int]) -> None:
    assert parse_block_list(text) == frozenset(expected)


@pytest.mark.parametrize(
    "text", ["", " ", "a", "1-", "-1", "3-1", "1,,2", "1..3", "9999", "0-9999"]
)
def test_a_bad_block_list_says_how_to_write_it(
    capsys: pytest.CaptureFixture[str], text: str
) -> None:
    err = usage_error(capsys, *REQUIRED, "--blocks", text)
    assert "--blocks" in err and "0-13,20" in err


def test_a_control_character_of_a_value_is_escaped_in_the_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *REQUIRED, "--blocks", "\x1b[31m")
    assert "\x1b" not in err


def test_building_the_parser_does_not_load_torch_or_pydantic() -> None:
    import subprocess  # noqa: PLC0415

    code = (
        "import sys; from anima_merger import cli; cli._parse(['compat-fix', "
        "'--keep','a','--fix','b','--out','c']); "
        "sys.exit(int('torch' in sys.modules or 'pydantic' in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], check=False)  # noqa: S603
    assert done.returncode == 0


def test_the_command_is_listed_in_the_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "compat-fix" in out
