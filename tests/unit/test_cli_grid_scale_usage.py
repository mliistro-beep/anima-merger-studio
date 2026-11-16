"""`grid` with the scale axis: the usage errors that need no file are exit code 2 and say what to
write."""

import pytest

from anima_merger import cli
from anima_merger.cli import main
from anima_merger.cli_blocks_parser import VALUE_LIMIT
from anima_merger.preview.block_ranges import MAX_BLOCK_NUMBER as MAX_BLOCKS
from anima_merger.preview.grid_axes import SCALE_LIMIT
from anima_merger.preview.request import MAX_BLOCKS as REQUEST_MAX_BLOCKS
from anima_merger.preview.request import MAX_STRENGTH

BASE = [
    "grid", "--model", "/m/a.safetensors", "--prompt", "a cat",
    "--lora", "/l/s.safetensors", "--strength", "0.8",
]  # fmt: skip
SCALED = [*BASE, "--x", "scale=0,0.5,1", "--scale-blocks", "12-15"]


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    code = main(list(argv))
    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    return captured.err


def test_the_scale_axis_and_its_options_are_parsed() -> None:
    args = cli._parse([*SCALED, "--scale-lora", "1", "--y", "seed=1,2"])

    assert [(a.name, a.values) for a in args.axes] == [
        ("scale", ("0", "0.5", "1")), ("seed", ("1", "2")),
    ]  # fmt: skip
    assert args.scale_lora == 1
    assert [(i.first, i.last) for i in args.scale_items] == [(12, 15)]


def test_the_scale_lora_is_the_first_one_by_default_and_the_list_is_one_selection() -> None:
    args = cli._parse([*BASE, "--x", "scale=0.5", "--scale-blocks", "8-11,16-19,3"])

    assert args.scale_lora == 1
    assert [(i.first, i.last) for i in args.scale_items] == [(8, 11), (16, 19), (3, 3)]


def test_the_scale_limits_are_those_of_the_request() -> None:
    assert SCALE_LIMIT == MAX_STRENGTH == VALUE_LIMIT
    assert MAX_BLOCKS == REQUEST_MAX_BLOCKS


@pytest.mark.parametrize("values", ["0, 1", " 1 ,2", "1_0", "\uff11,2", "0,0.5\u00a0"])
def test_numbers_are_ascii_without_spaces_or_underscores(
    capsys: pytest.CaptureFixture[str], values: str
) -> None:
    text = usage_error(capsys, *BASE, "--x", f"scale={values}", "--scale-blocks", "3")

    assert "not a number" in text and "no spaces" in text and "--x scale" in text


def test_the_other_numeric_axes_are_as_strict() -> None:
    with pytest.raises(SystemExit):
        cli._parse([*BASE, "--x", "cfg=1_0,2"])


@pytest.mark.parametrize("values", ["1,1.0", "0,-0"])
def test_the_same_number_written_twice_is_refused(
    capsys: pytest.CaptureFixture[str], values: str
) -> None:
    text = usage_error(capsys, *BASE, "--x", f"scale={values}", "--scale-blocks", "3")

    assert "same number" in text


def test_the_scale_axis_works_on_any_of_the_three_axes() -> None:
    args = cli._parse([*BASE, "--x", "seed=1,2", "--y", "cfg=4,5", "--z", "scale=0,1",
                       "--scale-blocks", "3"])  # fmt: skip

    assert [a.name for a in args.axes] == ["seed", "cfg", "scale"]


def test_a_scale_axis_without_the_blocks_says_to_give_them(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = usage_error(capsys, *BASE, "--x", "scale=0,0.5")

    assert "--scale-blocks" in text and "scale" in text and "12-15" in text


def test_the_blocks_without_the_axis_say_to_add_the_axis(
    capsys: pytest.CaptureFixture[str],
) -> None:
    text = usage_error(capsys, *BASE, "--x", "seed=1,2", "--scale-blocks", "12-15")

    assert "scale=" in text and "--scale-blocks" in text


@pytest.mark.parametrize(
    "options",
    [["--scale-lora", "1"], ["--scale-blocks", "3"], ["--scale-blocks", "3", "--scale-lora", "1"]],
)
def test_the_scale_options_without_the_axis_say_they_are_read_only_with_a_scale_axis(
    capsys: pytest.CaptureFixture[str], options: list[str]
) -> None:
    text = usage_error(capsys, *BASE, "--x", "seed=1,2", *options)

    assert "only with a `scale` axis" in text and "--x scale=0,0.5,1" in text
    assert options[0] in text


def test_the_scale_options_are_always_set_for_the_run() -> None:
    args = cli._parse([*BASE, "--x", "seed=1,2"])

    assert args.scale_items == () and args.scale_lora == 1


def test_too_many_items_or_a_block_that_cannot_exist_are_refused_before_any_expansion(
    capsys: pytest.CaptureFixture[str],
) -> None:
    many = ",".join(str(n) for n in range(MAX_BLOCKS + 1))

    text = usage_error(capsys, *BASE, "--x", "scale=0.5", "--scale-blocks", many)
    assert "--scale-blocks" in text and str(MAX_BLOCKS) in text and "at most" in text
    text = usage_error(capsys, *BASE, "--x", "scale=0.5", "--scale-blocks", "0-999")
    assert "--scale-blocks" in text and f"{MAX_BLOCKS - 1}" in text


def test_the_limit_of_items_and_blocks_is_accepted() -> None:
    items = ",".join(str(n) for n in range(MAX_BLOCKS))
    args = cli._parse([*BASE, "--x", "scale=0.5", "--scale-blocks", items])

    assert len(args.scale_items) == MAX_BLOCKS
    assert cli._parse([*BASE, "--x", "scale=0.5", "--scale-blocks", "255"]).scale_items


@pytest.mark.parametrize("number", ["0", "2", "-1"])
def test_the_scale_lora_must_be_one_of_the_loras(
    capsys: pytest.CaptureFixture[str], number: str
) -> None:
    text = usage_error(capsys, *SCALED, "--scale-lora", number)

    assert "--scale-lora" in text and "1 --lora" in text


def test_the_scale_needs_a_lora(capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["grid", "--model", "/m/a.safetensors", "--prompt", "a cat", "--x", "scale=0,0.5",
            "--scale-blocks", "3"]  # fmt: skip

    text = usage_error(capsys, *argv)

    assert "--lora" in text and "scale" in text


@pytest.mark.parametrize(
    ("blocks", "fragment"),
    [
        ("", "--scale-blocks is empty"),
        ("a-b", "--scale-blocks: 'a-b'"),
        ("5-2", "--scale-blocks: the range '5-2'"),
        ("3,", "--scale-blocks has an empty item"),
        ("3,3", "lists 3 twice"),
    ],
)
def test_the_blocks_name_their_own_option_in_the_errors(
    capsys: pytest.CaptureFixture[str], blocks: str, fragment: str
) -> None:
    text = usage_error(capsys, *BASE, "--x", "scale=0.5", "--scale-blocks", blocks)

    assert fragment in text and "--blocks" not in text.replace("--scale-blocks", "")


@pytest.mark.parametrize(
    ("values", "fragment"),
    [
        ("0,x", "not a number"),
        ("0,nan", "not a number"),
        ("0,inf", "not a number"),
        ("0.5,0.50", "same number"),
        ("0,11", "between -10 and 10"),
        ("-10.5", "between -10 and 10"),
    ],
)
def test_the_values_of_the_scale_axis_are_numbers_inside_the_limits(
    capsys: pytest.CaptureFixture[str], values: str, fragment: str
) -> None:
    text = usage_error(capsys, *BASE, "--x", f"scale={values}", "--scale-blocks", "3")

    assert fragment in text and "--x scale" in text


def test_the_limits_are_included() -> None:
    args = cli._parse([*BASE, "--x", "scale=-10,10", "--scale-blocks", "3"])

    assert args.axes[0].values == ("-10", "10")


def test_the_scale_axis_cannot_go_with_a_model_axis(capsys: pytest.CaptureFixture[str]) -> None:
    text = usage_error(capsys, *SCALED, "--y", "model=/m/a.safetensors,/m/b.safetensors")

    assert "model" in text and "scale" in text


def test_the_scale_axis_goes_with_a_merge_and_its_axes() -> None:
    args = cli._parse(
        [
            "grid",
            "--merge",
            "/m/a.safetensors",
            "/m/b.safetensors",
            "--prompt",
            "a cat",
            "--weights",
            "global=0.5",
            "--lora",
            "/l/s.safetensors",
            "--x",
            "scale=0,0.5",
            "--scale-blocks",
            "3",
        ]  # fmt: skip
    )

    assert args.axes[0].name == "scale" and args.merge is not None


def test_the_options_are_in_the_help_of_the_queue_lines() -> None:
    args = cli._parse(["grid", "--queue", "/q/file.txt"])

    assert args.scale_blocks is None and args.scale_lora is None
