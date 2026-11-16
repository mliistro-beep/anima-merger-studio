"""`blocks`: the command line is checked before anything is read; a usage error is exit code 2."""

import pytest

from anima_merger import cli
from anima_merger.cli import main
from anima_merger.cli_blocks_parser import VALUE_LIMIT
from anima_merger.preview.grid_axes import MAX_CELLS
from anima_merger.preview.request import MAX_STRENGTH

BASE = ["blocks", "--model", "/m/a.safetensors", "--prompt", "a cat", "--lora", "/l/s.safetensors"]


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    code = main(list(argv))
    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    return captured.err


def test_the_defaults_are_four_groups_and_a_value_of_zero() -> None:
    args = cli._parse(BASE)

    assert (args.value, args.group_count, args.block_items) == (0.0, 4, None)
    assert args.merge is None and args.method is None


def test_the_options_of_blocks_and_of_generate_are_read() -> None:
    args = cli._parse(
        [
            *BASE,
            "--strength",
            "0.8",
            "--value",
            "-0.5",
            "--groups",
            "6",
            "--seed",
            "3",
            "--no-hash",
            "--check",
            "--out",
            "/o",
        ]  # fmt: skip
    )

    assert (args.value, args.group_count, args.seed, args.no_hash, args.check) == (
        -0.5, 6, 3, True, True,
    )  # fmt: skip
    assert args.lora_groups[0].strength == 0.8


def test_a_list_of_blocks_gives_one_item_each_and_replaces_the_groups() -> None:
    args = cli._parse([*BASE, "--blocks", "0-10,18-27"])

    assert [item.text for item in args.block_items] == ["0-10", "18-27"]
    assert args.group_count is None


def test_the_limit_of_the_value_is_that_of_a_strength() -> None:
    assert VALUE_LIMIT == MAX_STRENGTH


def test_more_loras_than_the_analysed_one_are_kept_fixed() -> None:
    args = cli._parse([*BASE, "--lora", "/l/b.safetensors", "--strength", "0.3"])

    assert [group.path.name for group in args.lora_groups] == ["s.safetensors", "b.safetensors"]


def test_without_a_lora_the_usage_says_what_to_add(capsys: pytest.CaptureFixture[str]) -> None:
    error = usage_error(capsys, *BASE[:-2])

    assert "--lora FILE" in error and "analyse" in error


def test_merge_is_not_a_choice_of_blocks(capsys: pytest.CaptureFixture[str]) -> None:
    error = usage_error(capsys, *BASE[:-2], "--merge", "/m/a.safetensors", "/m/b.safetensors")

    assert "unrecognized arguments" in error or "--merge" in error


def test_the_model_and_the_prompt_are_needed(capsys: pytest.CaptureFixture[str]) -> None:
    assert "--model" in usage_error(capsys, "blocks", "--prompt", "p", "--lora", "/l/s.safetensors")
    assert "--prompt" in usage_error(
        capsys, "blocks", "--model", "/m/a.safetensors", "--lora", "/l/s.safetensors"
    )


@pytest.mark.parametrize(
    ("more", "match"),
    [
        (["--groups", "2", "--blocks", "0-3"], "not both"),
        (["--groups", "0"], "1 or more"),
        (["--groups", str(MAX_CELLS - 1)], "limit is 100"),
        (["--value", "nan"], "finite"),
        (["--value", "x"], "not a number"),
        (["--value", "11"], "between -10 and 10"),
        (["--value", "-10.5"], "between -10 and 10"),
        (["--blocks", "1,,2"], "empty item"),
        (["--blocks", "5-2"], "ends before"),
        (["--blocks", "1,1"], "twice"),
        (["--blocks", ",".join(str(n) for n in range(MAX_CELLS))], "limit is 100"),
    ],
)
def test_each_wrong_value_names_what_is_wrong(
    capsys: pytest.CaptureFixture[str], more: list[str], match: str
) -> None:
    assert match in usage_error(capsys, *BASE, *more)


def test_a_value_of_one_changes_nothing_and_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = usage_error(capsys, *BASE, "--value", "1")

    assert "--value 1" in error and "same as the reference" in error


def test_the_help_says_only_the_main_blocks_are_scaled(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["blocks", "--help"]) == 0

    text = " ".join(capsys.readouterr().out.split())
    assert "Only the main blocks" in text and "adapter" in text and "final layer" in text
    assert "not the same as the LoRA off" in text


def test_a_strength_of_zero_on_the_analysed_lora_is_refused(
    capsys: pytest.CaptureFixture[str],
) -> None:
    error = usage_error(capsys, *BASE, "--strength", "0")

    assert "--strength 0" in error and "reference" in error and "LoRA off" in error
