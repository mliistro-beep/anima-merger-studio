"""`grid`: the command line is checked before anything is read; a usage error is exit code 2."""

import pytest

from anima_merger import cli
from anima_merger.cli import main

BASE = ["grid", "--model", "/m/a.safetensors", "--prompt", "a cat on a red sofa"]
MERGE = ["grid", "--merge", "/m/a.safetensors", "/m/b.safetensors", "--prompt", "a cat"]


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    code = main(list(argv))
    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    return captured.err


def test_the_command_parses_the_base_options_and_up_to_three_axes() -> None:
    args = cli._parse(
        [
            *BASE,
            "--x",
            "seed=1,2",
            "--y",
            "steps=10,20",
            "--z",
            "cfg=4,5",
            "--lora",
            "/l/s.safetensors",
            "--strength",
            "0.5",
            "--no-hash",
            "--check",
            "--out",
            "/g/folder",
        ]  # fmt: skip
    )

    assert [(a.flag, a.name, a.values) for a in args.axes] == [
        ("x", "seed", ("1", "2")), ("y", "steps", ("10", "20")), ("z", "cfg", ("4", "5")),
    ]  # fmt: skip
    assert args.check and args.no_hash and str(args.out) == "/g/folder"


def test_without_an_axis_the_usage_says_how_to_give_one(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--x" in usage_error(capsys, *BASE)


def test_a_y_axis_without_an_x_axis(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--x first" in usage_error(capsys, *BASE, "--y", "seed=1,2")


@pytest.mark.parametrize(
    ("axis", "fragment"),
    [
        ("seed", "NAME=VALUE1,VALUE2"),
        ("colour=1,2", "unknown axis"),
        ("seed=1,x", "whole number"),
        ("prompt=purple,blue", "not in --prompt"),
        ("strength1=0.5,1", "no LoRA 1"),
        ("weight=0.2,0.8", "--merge"),
        ("method=slerp,weighted_sum", "--merge"),
    ],
)
def test_an_axis_that_cannot_be_used_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], axis: str, fragment: str
) -> None:
    assert fragment in usage_error(capsys, *BASE, "--x", axis)


def test_the_same_axis_twice_and_too_many_cells(capsys: pytest.CaptureFixture[str]) -> None:
    assert "twice" in usage_error(capsys, *BASE, "--x", "seed=1,2", "--y", "seed=3,4")
    many = ",".join(str(n) for n in range(11))
    message = usage_error(capsys, *BASE, "--x", f"seed={many}", "--y", f"steps={many}")
    assert "121 cells" in message and "limit is 100" in message


def test_the_model_axis_is_not_for_a_merge(capsys: pytest.CaptureFixture[str]) -> None:
    assert "cannot be used with --merge" in usage_error(
        capsys, *MERGE, "--weights", "global=0.5", "--x", "model=/m/a.safetensors,/m/b.safetensors"
    )


def test_the_weight_axis_refuses_the_other_ways_of_giving_weights(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "--weights" in usage_error(
        capsys, *MERGE, "--weights", "global=0.5", "--x", "weight=0.2,0.8"
    )


def test_a_method_axis_is_checked_against_the_number_of_models(
    capsys: pytest.CaptureFixture[str],
) -> None:
    message = usage_error(
        capsys, *MERGE, "--weights", "global=0.5", "--x", "method=weighted_sum,add_difference"
    )

    assert "add_difference" in message and "exactly 3 models" in message


def test_a_method_axis_with_an_unknown_method(capsys: pytest.CaptureFixture[str]) -> None:
    assert "unknown method" in usage_error(
        capsys, *MERGE, "--weights", "global=0.5", "--x", "method=weighted_sum,nonsense"
    )


def test_a_method_that_needs_weights_needs_them_from_the_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    message = usage_error(capsys, *MERGE, "--x", "method=weighted_sum,slerp")

    assert "needs weights" in message


def test_a_weight_axis_gives_the_weights_a_method_needs() -> None:
    args = cli._parse([*MERGE, "--x", "weight=0.2,0.8"])

    assert args.axes[0].name == "weight"


def test_the_options_of_generate_are_still_checked(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--merge" in usage_error(capsys, *BASE, "--method", "slerp", "--x", "seed=1,2")
    assert "--weights comes after a --lora" in usage_error(
        capsys, *MERGE, "--lora", "/l/x.safetensors", "--weights", "global=0.5", "--x", "seed=1,2"
    )


def test_a_grid_folder_is_not_a_png_name() -> None:
    args = cli._parse([*BASE, "--x", "seed=1,2", "--out", "/g/folder.png"])

    assert str(args.out) == "/g/folder.png"


def test_a_method_axis_with_valid_methods_is_accepted() -> None:
    args = cli._parse([*MERGE, "--weights", "global=0.5", "--x", "method=weighted_sum,slerp"])

    assert args.axes[0].values == ("weighted_sum", "slerp")


def test_a_method_axis_that_brings_a_method_with_weights_needs_them_from_the_command(
    capsys: pytest.CaptureFixture[str],
) -> None:
    message = usage_error(
        capsys, *MERGE, "--method", "cosine_a", "--x", "method=cosine_a,weighted_sum"
    )

    assert "the method weighted_sum" in message and "needs weights" in message


@pytest.mark.parametrize("value", ["--5", "9" * 5000])
def test_a_seed_that_is_not_a_plain_number_is_a_usage_error_without_a_traceback(
    capsys: pytest.CaptureFixture[str], value: str
) -> None:
    message = usage_error(capsys, *BASE, "--x", f"seed={value},1")

    assert "whole number" in message and "Traceback" not in message
    assert len(message) < 2000


def test_numbers_that_are_the_same_are_a_usage_error_naming_both(
    capsys: pytest.CaptureFixture[str],
) -> None:
    message = usage_error(capsys, *BASE, "--x", "seed=1,01")

    assert "'1' and '01'" in message


def test_the_help_says_the_weight_axis_takes_plain_numbers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["grid", "--help"]) == 0
    text = " ".join(capsys.readouterr().out.split())

    assert "weight=0.3,0.5,0.7" in text and "--weights global=VALUE" in text
    assert "written as global=VALUE" not in text
    assert "about 10 seconds per load" in text and "adds about 40 seconds" in text
