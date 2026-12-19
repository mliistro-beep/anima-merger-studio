"""A job spec and the command lines made from it."""

import argparse
import os
import sys
from pathlib import Path

import pytest

from anima_merger.cli import build_parsers
from anima_merger.cli_parsers import SafeArgumentParser
from anima_merger.jobs import spec as spec_module
from anima_merger.jobs.spec import (
    KNOWN_COMMANDS,
    InvalidJobSpec,
    JobSpec,
    copyable_command,
    equivalent_command,
    job_args,
    job_command,
)


def test_the_command_runs_the_python_of_the_app_isolated_in_utf8_with_events() -> None:
    assert job_command(("convert", "a.safetensors")) == [
        sys.executable,
        "-I",
        "-X",
        "utf8",
        "-m",
        "anima_merger",
        "--events",
        "convert",
        "a.safetensors",
    ]


def test_a_spec_keeps_its_label_and_arguments_and_makes_its_command() -> None:
    spec = JobSpec("Convert a", ("convert", "a.safetensors"))

    assert spec.label == "Convert a"
    assert spec.command == job_command(("convert", "a.safetensors"))


def test_the_arguments_are_copied_into_a_tuple() -> None:
    spec = JobSpec("x", ["inspect", "a"])  # type: ignore[arg-type]

    assert spec.args == ("inspect", "a")


@pytest.mark.parametrize(
    ("label", "args"),
    [
        ("", ("inspect",)),
        ("   ", ("inspect",)),
        ("x", ()),
        ("x", "inspect a"),  # a shell string is not an argument list
        ("x", ("inspect", 3)),
        ("x", ("inspect", "a\x00b")),
    ],
)
def test_an_invalid_spec_is_refused_with_a_typed_error(label: str, args: object) -> None:
    with pytest.raises(InvalidJobSpec):
        JobSpec(label, args)  # type: ignore[arg-type]


def test_equivalent_command_quotes_for_a_posix_shell() -> None:
    text = equivalent_command(("convert", "my model.safetensors", "--note=$HOME", "it's"))

    assert text == "anima-merger convert 'my model.safetensors' '--note=$HOME' 'it'\"'\"'s'"


def test_equivalent_command_quotes_for_windows_when_there_is_no_posix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(spec_module, "_POSIX", False)

    assert equivalent_command(("convert", "my model.safetensors")) == (
        'anima-merger convert "my model.safetensors"'
    )


def test_equivalent_command_does_not_carry_events() -> None:
    assert "--events" not in equivalent_command(("inspect", "a"))


def test_the_known_commands_are_the_commands_of_the_real_parser() -> None:
    root = build_parsers()[0]
    (subparsers,) = (a for a in root._actions if isinstance(a, argparse._SubParsersAction))
    # `gui` opens the window and `license` only prints texts: neither is ever a job
    assert set(KNOWN_COMMANDS) == set(subparsers.choices) - {"gui", "license"}


@pytest.mark.parametrize("name", ["", "--version", "-m", "rm", "Inspect", "--events", "bad"])
def test_a_job_must_start_with_a_known_command(name: str) -> None:
    with pytest.raises(InvalidJobSpec, match="command"):
        JobSpec("x", (name, "a"))


def test_every_known_command_is_accepted() -> None:
    for name in KNOWN_COMMANDS:
        assert JobSpec(name, (name,)).args == (name,)


def test_a_label_is_made_safe_to_show() -> None:
    spec = JobSpec("Merge \u202eevil\nline\x1b[2J", ("inspect", "a"))

    assert spec.label == "Merge <U+202E>evil<U+000A>line<U+001B>[2J"


def test_a_label_of_only_invisible_characters_is_refused_when_empty_after_strip() -> None:
    with pytest.raises(InvalidJobSpec):
        JobSpec("  \t ", ("inspect",))


def test_equivalent_command_is_display_safe() -> None:
    text = equivalent_command(("inspect", "a\nb", "\u202e.safetensors", "x\x1b[2J"))

    assert "\n" not in text
    assert "\u202e" not in text and "\x1b" not in text
    assert "<U+000A>" in text and "<U+202E>" in text and "<U+001B>" in text


def test_copyable_command_is_the_quoted_line_for_plain_arguments() -> None:
    assert copyable_command(("convert", "my model.safetensors")) == (
        "anima-merger convert 'my model.safetensors'"
    )


@pytest.mark.parametrize("bad", ["a\nb", "x\x1b[2J", "\u202e", "tab\there", "a\u2028b"])
def test_copyable_command_is_none_when_an_argument_is_not_plain_text(bad: str) -> None:
    assert copyable_command(("inspect", bad)) is None


def test_copyable_command_is_none_when_there_is_no_posix_shell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(spec_module, "_POSIX", False)

    assert copyable_command(("inspect", "a")) is None


def test_job_args_makes_paths_absolute_and_puts_positionals_after_a_double_dash(
    tmp_path: Path,
) -> None:
    args = job_args(
        "convert",
        options=("--force", ("--out", "-odd name"), ("--note", "")),
        positionals=(Path("-x.safetensors"), "already text"),
    )

    assert args == (
        "convert",
        "--force",
        "--out=-odd name",
        "--note=",
        "--",
        os.path.abspath("-x.safetensors"),
        "already text",
    )
    assert os.path.isabs(args[5])


def test_job_args_without_positionals_has_no_double_dash() -> None:
    assert job_args("models", options=("--json",)) == ("models", "--json")


@pytest.mark.parametrize(
    "option", ["out", "-o", "--a=b", ("out", "v"), ("--a=b", "v"), ("-o", "v"), ("--a", 3)]
)
def test_job_args_refuses_a_badly_formed_option(option: object) -> None:
    with pytest.raises(InvalidJobSpec, match="option"):
        job_args("convert", options=(option,))  # type: ignore[arg-type]


def test_the_real_parser_takes_a_dash_leading_file_name_after_a_double_dash() -> None:
    inspect_parser = build_parsers()[1]

    args = inspect_parser.parse_args(["--", "-x.safetensors"])

    assert [str(p) for p in args.paths] == ["-x.safetensors"]


def test_the_real_convert_parser_takes_an_option_value_with_a_dash_and_a_positional_after() -> None:
    convert_parser = build_parsers()[3]["convert"]

    args = convert_parser.parse_args(["--precision=fp16", "--out=-o.safetensors", "--", "-a"])

    assert args.out == Path("-o.safetensors")
    assert args.file == Path("-a")


def test_the_parsers_take_no_abbreviated_options() -> None:
    parsers = build_parsers()
    assert all(
        isinstance(p, SafeArgumentParser) for p in (parsers[0], parsers[1], *parsers[3].values())
    )
    with pytest.raises(SystemExit):
        parsers[1].parse_args(["--summary", "a"])  # --summary-only abbreviated


def test_job_args_gives_a_list_of_paths_after_its_option_made_absolute() -> None:
    args = job_args(
        "explore",
        options=(("--prompt", "-a cat"),),
        path_lists=(("--merge", (Path("a.safetensors"), Path("/m/b.safetensors"))),),
    )

    assert args == (
        "explore",
        "--prompt=-a cat",
        "--merge",
        str(Path.cwd() / "a.safetensors"),
        "/m/b.safetensors",
    )


@pytest.mark.parametrize(
    "path_list",
    [("merge", (Path("/a"),)), ("--merge", ()), ("--merge", ("/a",))],
)
def test_job_args_refuses_a_badly_formed_list_of_paths(path_list: object) -> None:
    with pytest.raises(InvalidJobSpec):
        job_args("explore", path_lists=(path_list,))  # type: ignore[arg-type]


def test_a_file_whose_name_starts_with_a_dash_stays_a_value_in_a_list_of_paths() -> None:
    args = job_args("explore", path_lists=(("--merge", (Path("-x.safetensors"),)),))

    assert args == ("explore", "--merge", str(Path.cwd() / "-x.safetensors"))


def test_a_job_runs_in_the_folder_of_the_app_unless_it_names_one() -> None:
    assert JobSpec("x", ("inspect", "a")).cwd is None
    assert JobSpec("x", ("inspect", "a"), cwd=Path("/m")).cwd == Path("/m")


def test_the_working_folder_of_a_job_must_be_absolute() -> None:
    with pytest.raises(InvalidJobSpec, match="folder"):
        JobSpec("x", ("inspect", "a"), cwd=Path("relative"))
