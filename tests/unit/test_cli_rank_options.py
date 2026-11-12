"""The rank rule options of `lora-resize` and `lora-merge`: every usage rule is exit code 2."""

import argparse
import math

import pytest

from anima_merger.cli import main
from anima_merger.cli_rank_options import (
    DYNAMIC_METHODS,
    RANK_METHODS,
    RANK_PARAM_RANGES,
    finite_param,
)
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.lora_rank_rules import RankMethod, RankRule

RESIZE = ["lora-resize", "a.safetensors", "--out", "o.safetensors"]
MERGE = ["lora-merge", "--out", "o.safetensors", "--lora", "a.safetensors", "--mode", "svd"]


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    assert main(list(argv)) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    return captured.err


def test_the_method_names_match_the_core_enum() -> None:
    assert tuple(method.value for method in RankMethod) == RANK_METHODS
    assert tuple(m.value for m in RankMethod if m is not RankMethod.FIXED) == DYNAMIC_METHODS


@pytest.mark.parametrize("method", DYNAMIC_METHODS)
def test_the_ranges_written_in_the_parser_agree_with_the_core(method: str) -> None:
    text, test = RANK_PARAM_RANGES[method]
    for value in (-1.0, 0.0, 0.5, 1.0, 1.0000001, 2.0, 100.0):
        try:
            RankRule(RankMethod(method), value, 8)
            accepted = True
        except Exception:
            accepted = False
        assert test(value) == accepted, (method, value, text)


def test_fixed_by_default_without_rank_says_to_add_rank_or_choose_a_method(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *RESIZE)
    assert "--rank N" in err and "--rank-method" in err and "sv_fro" in err


def test_explicit_fixed_without_rank_is_the_same_error(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *RESIZE, "--rank-method", "fixed")
    assert "needs --rank N" in err


@pytest.mark.parametrize("method", DYNAMIC_METHODS)
def test_a_dynamic_method_without_a_parameter_is_refused(
    method: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *RESIZE, "--rank-method", method)
    assert f"--rank-method {method} needs --rank-param X" in err
    assert RANK_PARAM_RANGES[method][0] in err


def test_a_parameter_with_the_fixed_method_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *RESIZE, "--rank", "16", "--rank-param", "0.9")
    assert "--rank-param only applies" in err and "sv_fro" in err
    err = usage_error(capsys, *RESIZE, "--rank", "16", "--rank-method", "fixed",
                      "--rank-param", "0.9")  # fmt: skip
    assert "--rank-param only applies" in err


@pytest.mark.parametrize(
    ("method", "param"),
    [
        ("sv_ratio", "1"),
        ("sv_ratio", "0.5"),
        ("sv_cumulative", "0"),
        ("sv_cumulative", "1.01"),
        ("sv_fro", "0"),
        ("sv_fro", "-0.2"),
        ("sv_fro", "1.5"),
        ("sv_knee", "0"),
        ("sv_knee", "-1"),
    ],
)
def test_a_parameter_out_of_the_range_of_its_method_is_refused(
    method: str, param: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *RESIZE, "--rank-method", method, "--rank-param", param)
    assert method in err and RANK_PARAM_RANGES[method][0] in err


@pytest.mark.parametrize("param", ["nan", "inf", "-inf", "abc", ""])
def test_a_parameter_that_is_not_a_finite_number_is_refused(
    param: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *RESIZE, "--rank-method", "sv_fro", f"--rank-param={param}")
    assert "finite number" in err


def test_finite_param_returns_the_float() -> None:
    assert finite_param("0.95") == 0.95
    assert not math.isnan(finite_param("2"))


@pytest.mark.parametrize("rank", ["0", "-3", str(MAX_LORA_RANK + 1), "x", "1.5"])
def test_a_rank_outside_what_a_lora_holds_is_refused(
    rank: str, capsys: pytest.CaptureFixture[str]
) -> None:
    err = usage_error(capsys, *RESIZE, "--rank", rank)
    assert str(MAX_LORA_RANK) in err


@pytest.mark.parametrize(
    "extra",
    [
        ["--rank", "16"],
        ["--rank-method", "sv_fro", "--rank-param", "0.95"],
        ["--rank-method", "sv_knee", "--rank-param", "1", "--rank", "64"],
    ],
)
def test_valid_combinations_parse(extra: list[str]) -> None:
    from anima_merger import cli

    args = cli._parse([*RESIZE, *extra])
    assert args.command == "lora-resize"


# --- lora-merge ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "option", [["--rank-method", "sv_fro"], ["--rank-param", "0.9"], ["--rank-method", "fixed"]]
)
def test_lora_merge_rank_rule_options_need_the_svd_mode(
    option: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    argv = ["lora-merge", "--out", "o.safetensors", "--lora", "a.safetensors", *option]
    err = usage_error(capsys, *argv)
    assert option[0] in err and "--mode svd" in err


def test_lora_merge_with_a_dynamic_method_still_needs_the_rank_as_the_maximum(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *MERGE, "--rank-method", "sv_fro", "--rank-param", "0.9")
    assert "--rank" in err and "maximum" in err


def test_lora_merge_dynamic_method_alone_asks_for_both_in_one_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *MERGE, "--rank-method", "sv_fro")
    message = err[err.index("error:") :]
    assert "--rank N" in message and "--rank-param X" in message and "maximum" in message


def test_lora_merge_dynamic_method_without_parameter(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *MERGE, "--rank", "32", "--rank-method", "sv_ratio")
    assert "--rank-method sv_ratio needs --rank-param X" in err


def test_lora_merge_parameter_out_of_range_and_with_fixed(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *MERGE, "--rank", "32", "--rank-method", "sv_fro",
                      "--rank-param", "2")  # fmt: skip
    assert "sv_fro" in err and "above 0 and at most 1" in err
    err = usage_error(capsys, *MERGE, "--rank", "32", "--rank-param", "0.5")
    assert "--rank-param only applies" in err


def test_lora_merge_valid_rule_and_fixed_with_a_rank_parse() -> None:
    from anima_merger import cli

    assert cli._parse([*MERGE, "--rank", "32", "--rank-method", "sv_fro", "--rank-param", "0.95"])
    assert cli._parse([*MERGE, "--rank", "32", "--rank-method", "fixed"])


def test_rank_rule_for_builds_the_rule_of_the_command_line() -> None:
    from argparse import Namespace

    from anima_merger.cli_rank_options import rank_rule_for

    fixed_rule = rank_rule_for(Namespace(rank_method=None, rank_param=None), 16)
    assert fixed_rule == RankRule(RankMethod.FIXED, None, 16)
    rule = rank_rule_for(Namespace(rank_method="sv_fro", rank_param=0.95), 32)
    assert rule == RankRule(RankMethod.SV_FRO, 0.95, 32)


# --- a command that allows only some of the methods ------------------------------------------


def parser_with(methods: tuple[str, ...], advice: str = "") -> argparse.ArgumentParser:
    from anima_merger.cli_parsers import SafeArgumentParser
    from anima_merger.cli_rank_options import add_rank_rule_options

    parser = SafeArgumentParser(prog="t")
    add_rank_rule_options(parser, "help", methods, advice)
    return parser


def test_a_command_can_allow_only_some_of_the_methods(capsys: pytest.CaptureFixture[str]) -> None:
    parser = parser_with(("fixed", "sv_fro"))
    assert parser.parse_args(["--rank-method", "sv_fro"]).rank_method == "sv_fro"
    with pytest.raises(SystemExit) as stop:
        parser.parse_args(["--rank-method", "sv_ratio"])
    assert stop.value.code == 2
    assert "'sv_ratio' cannot be used here." in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parser.parse_args(["--rank-method", "nonsense"])
    assert "invalid choice" in capsys.readouterr().err
    assert "fixed|sv_fro" in parser.format_help().replace("{", "").replace("}", "")


def test_a_refused_method_says_what_to_do_instead(capsys: pytest.CaptureFixture[str]) -> None:
    parser = parser_with(("fixed", "sv_fro"), "Do the other thing")
    with pytest.raises(SystemExit) as stop:
        parser.parse_args(["--rank-method", "sv_knee"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "'sv_knee' cannot be used here. Do the other thing" in err
    assert "invalid choice" not in err


def test_all_the_methods_are_allowed_by_default() -> None:
    parser = parser_with(RANK_METHODS)
    for method in RANK_METHODS:
        assert parser.parse_args(["--rank-method", method]).rank_method == method
