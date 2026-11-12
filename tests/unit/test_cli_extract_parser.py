"""The arguments of `extract`: every usage rule is exit code 2 and says what to do."""

import argparse

import pytest

from anima_merger import cli
from anima_merger.cli import main
from anima_merger.cli_extract_parser import DEFAULT_RANK, INCLUDE_GROUPS
from anima_merger.core.lora_extract_request import DEFAULT_EXTRACT_RANK, ExtractGroup

BASE = ["extract", "--base", "a.safetensors", "--tuned", "b.safetensors", "--out", "o.safetensors"]


def parse(argv: list[str]) -> argparse.Namespace:
    """The parsed arguments; a usage error is a failed assertion, not an exit."""
    try:
        return cli._parse(argv)
    except SystemExit as stop:
        raise AssertionError(f"the command line was refused (exit {stop.code})") from None


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert main(list(argv)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err


def test_the_defaults_are_the_ones_of_the_core() -> None:
    args = parse(BASE)
    assert args.command == "extract" and args.rank is None  # the default is applied by the run
    assert DEFAULT_RANK == DEFAULT_EXTRACT_RANK
    assert (args.rank_method, args.rank_param, args.include) == (None, None, ())
    assert (args.format, args.precision, args.no_hash, args.check, args.csv) == (
        "kohya", "keep", False, False, None,
    )  # fmt: skip
    assert str(args.base) == "a.safetensors" and str(args.tuned) == "b.safetensors"


def test_the_group_names_match_the_core() -> None:
    assert tuple(g.value for g in ExtractGroup if g is not ExtractGroup.ATTN_MLP) == INCLUDE_GROUPS


@pytest.mark.parametrize("missing", ["--base", "--tuned"])
def test_base_and_tuned_are_required_named_options(
    missing: str, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = list(BASE)
    index = argv.index(missing)
    del argv[index : index + 2]
    assert missing in usage_error(capsys, *argv)


def test_positionals_are_refused(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *BASE, "c.safetensors")
    assert "unrecognized arguments" in err


@pytest.mark.parametrize("method", ["sv_cumulative", "sv_knee"])
def test_the_rules_that_need_the_whole_spectrum_are_refused_with_the_advice(
    method: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *BASE, "--rank-method", method, "--rank-param", "0.9")
    assert f"'{method}' cannot be used here" in err
    assert "--rank 128" in err and "lora-resize" in err


def test_the_allowed_methods_parse() -> None:
    assert parse([*BASE, "--rank-method", "sv_fro", "--rank-param", "0.95"])
    assert parse([*BASE, "--rank-method", "sv_ratio", "--rank-param", "2", "--rank", "64"])
    assert parse([*BASE, "--rank-method", "fixed", "--rank", "8"])


def test_the_rank_method_shows_only_the_allowed_names_in_the_usage(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *BASE, "--rank-method", "nonsense")
    assert "fixed|sv_ratio|sv_fro" in err and "sv_knee" not in err.split("error:")[0]


@pytest.mark.parametrize(
    ("method", "param", "wanted"),
    [
        ("sv_ratio", "1", "above 1"),
        ("sv_fro", "0", "above 0 and at most 1"),
        ("sv_fro", "1.5", "above 0 and at most 1"),
    ],
)
def test_a_parameter_out_of_the_range_is_refused(
    method: str, param: str, wanted: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *BASE, "--rank-method", method, "--rank-param", param)
    assert method in err and wanted in err


def test_a_dynamic_method_without_a_parameter_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *BASE, "--rank-method", "sv_fro")
    assert "--rank-method sv_fro needs --rank-param X" in err


def test_a_parameter_with_the_fixed_default_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *BASE, "--rank-param", "0.9")
    assert "--rank-param only applies" in err


@pytest.mark.parametrize("param", ["nan", "inf", "-inf", "abc"])
def test_a_parameter_that_is_not_finite_is_refused(
    param: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *BASE, "--rank-method", "sv_fro", f"--rank-param={param}")
    assert "finite number" in err


@pytest.mark.parametrize("rank", ["0", "-1", "x", "100000"])
def test_a_rank_a_lora_cannot_hold_is_refused(
    rank: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "not a rank a LoRA can hold" in usage_error(capsys, *BASE, "--rank", rank)


def test_include_takes_a_comma_separated_list_and_keeps_each_group_once() -> None:
    assert parse([*BASE, "--include", "adaln"]).include == ("adaln",)
    both = parse([*BASE, "--include", "adaln,llm_adapter,adaln"]).include
    assert both == ("adaln", "llm_adapter")


@pytest.mark.parametrize("text", ["attn_mlp", "adaln,mlp", "", "adaln,,llm_adapter", "ADALN"])
def test_a_bad_include_names_the_valid_groups(
    text: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *BASE, f"--include={text}")
    assert "--include" in err
    assert "attention and MLP are always included; --include takes adaln and/or llm_adapter" in err


def test_csv_together_with_check_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *BASE, "--check", "--csv", "t.csv")
    assert "--csv cannot be used with --check" in err and "weights" in err


def test_check_alone_and_csv_alone_parse() -> None:
    assert parse([*BASE, "--check"]).check
    assert parse([*BASE, "--csv", "t.csv"]).csv is not None


@pytest.mark.parametrize("value", ["fp8", "int8"])
def test_a_precision_a_lora_cannot_use_is_refused(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "invalid choice" in usage_error(capsys, *BASE, "--precision", value)


def test_every_format_and_precision_parses() -> None:
    for extra in (["--format", "peft"], ["--precision", "bf16"], ["--no-hash"]):
        assert parse([*BASE, *extra])


def test_the_command_is_listed_in_the_help_and_in_the_module_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "extract" in out and "difference between a base checkpoint" in out
    assert "extract" in cli.__doc__.split("Exit codes")[0] if cli.__doc__ else False
    assert "extract" in cli._build_parsers()[0].epilog  # type: ignore[operator]
