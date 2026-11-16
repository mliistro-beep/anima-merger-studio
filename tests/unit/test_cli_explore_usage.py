"""`explore`: the command line is checked before anything is read; a usage error is exit code 2."""

import random

import pytest

from anima_merger import cli
from anima_merger.cli import main
from anima_merger.cli_explore_parser import check_explore_args
from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.preview.explore_seeds import DEFAULT_COUNT, weight_seeds
from anima_merger.preview.grid_axes import MAX_CELLS

BASE = ["explore", "--merge", "/m/a.safetensors", "/m/b.safetensors", "--prompt", "a cat"]


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    code = main(list(argv))
    captured = capsys.readouterr()
    assert code == 2 and captured.out == ""
    return captured.err


def test_the_defaults_are_eight_cells_bounds_of_zero_and_one_and_a_fresh_explore_seed() -> None:
    args = cli._parse(BASE)

    assert DEFAULT_COUNT == 8 and args.count == 8
    assert (args.low, args.high, args.method, args.new_blocks) == (
        0.0, 1.0, "weighted_sum", "keep_a",
    )  # fmt: skip
    assert args.model is None and args.out is None
    assert (args.weights, args.preset, args.random_seed) == (None, None, None)
    assert args.weight_seeds == weight_seeds(args.explore_seed, 8)


def test_a_run_without_an_explore_seed_gets_another_each_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seeds = iter([11, 22])
    monkeypatch.setattr("anima_merger.cli_explore_parser.fresh_explore_seed", lambda: next(seeds))

    assert [cli._parse(BASE).explore_seed for _ in range(2)] == [11, 22]


def test_the_same_explore_seed_gives_the_same_weight_seeds_without_the_global_generator() -> None:
    random.seed(3)
    before = random.getstate()

    first = cli._parse([*BASE, "--explore-seed", "77", "--count", "5"])
    second = cli._parse([*BASE, "--explore-seed", "77", "--count", "5"])

    assert first.explore_seed == 77 and first.weight_seeds == second.weight_seeds
    assert len(first.weight_seeds) == 5
    assert random.getstate() == before


def test_the_options_of_explore_and_of_generate_are_read() -> None:
    args = cli._parse(
        [
            *BASE,
            "--method",
            "slerp",
            "--new-blocks",
            "from_source",
            "--low",
            "0.2",
            "--high",
            "0.8",
            "--count",
            "12",
            "--seed",
            "3",
            "--steps",
            "10",
            "--lora",
            "/l/s.safetensors",
            "--strength",
            "0.7",
            "--no-hash",
            "--check",
            "--out",
            "/o",
        ]  # fmt: skip
    )

    assert (args.method, args.new_blocks, args.low, args.high) == ("slerp", "from_source", 0.2, 0.8)
    assert (args.count, args.seed, args.steps, args.no_hash, args.check) == (12, 3, 10, True, True)
    assert args.lora_groups[0].strength == 0.7


def test_a_method_that_needs_weights_is_fine_as_the_weights_are_drawn() -> None:
    args = cli._parse([*BASE, "--method", "weighted_sum"])

    assert args.weights is None and args.random_seed is None  # the placeholder is not left behind


@pytest.mark.parametrize(
    ("more", "match"),
    [
        (["--count", "0"], "between 1 and 100"),
        (["--count", str(MAX_CELLS + 1)], "between 1 and 100"),
        (["--count", "-3"], "between 1 and 100"),
        (["--count", "x"], "not a whole number"),
        (["--low", "0.8", "--high", "0.2"], "above the upper bound"),
        (["--high", "1000"], "not a finite number"),
        (["--low", "nan"], "not a finite number"),
        (["--low", "1.5"], "above the upper bound"),
        (["--explore-seed", "-1"], "0 or more"),
        (["--explore-seed", "x"], "not a whole number"),
        (["--explore-seed", str(MAX_RANDOM_SEED + 1)], "too big"),
        (["--method", "add_difference"], "exactly 3 models"),
    ],
)
def test_each_wrong_value_names_what_is_wrong(
    capsys: pytest.CaptureFixture[str], more: list[str], match: str
) -> None:
    assert match in usage_error(capsys, *BASE, *more)


@pytest.mark.parametrize(
    "option", [["--weights", "global=0.5"], ["--preset", "flat"], ["--random-seed", "5"]]
)
def test_an_option_that_fixes_the_weights_is_refused_with_what_to_do(
    capsys: pytest.CaptureFixture[str], option: list[str]
) -> None:
    error = usage_error(capsys, *BASE, *option)

    assert f"{option[0]} fixes the weights" in error
    assert "explore draws" in error and "generate --merge" in error


def test_one_model_is_not_a_merge(capsys: pytest.CaptureFixture[str]) -> None:
    error = usage_error(capsys, "explore", "--merge", "/m/a.safetensors", "--prompt", "p")

    assert "at least two" in error and "--merge A B" in error


def test_the_merge_and_the_prompt_are_needed_and_model_is_not_offered(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "--merge" in usage_error(capsys, "explore", "--prompt", "p")
    assert "--prompt" in usage_error(
        capsys, "explore", "--merge", "/a.safetensors", "/b.safetensors"
    )
    assert "unrecognized" in usage_error(capsys, *BASE, "--model", "/m/c.safetensors")


def test_the_help_does_not_offer_the_options_that_fix_the_weights(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["explore", "--help"]) == 0

    text = " ".join(capsys.readouterr().out.split())
    assert "--explore-seed" in text and "--count" in text
    assert "--weights TEXT" not in text and "--preset {" not in text and "--model CKPT" not in text
    assert "--random-seed N  " not in text
    assert "options below (--method, --low, --high," in text


def test_the_placeholder_of_the_checks_is_on_a_copy_not_on_the_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser, *_ = cli._build_parsers()
    args = parser.parse_args([*BASE, "--explore-seed", "5", "--count", "2"])
    seen: list[tuple[bool, object, object]] = []

    def spy(checked: object, _parser: object) -> None:
        seen.append((checked is args, checked.random_seed, args.random_seed))  # type: ignore[attr-defined]

    monkeypatch.setattr("anima_merger.cli_explore_parser.check_base_args", spy)
    check_explore_args(args, parser)

    assert seen == [(False, 0, None)]  # the checks see a seed, the caller's arguments never do
    assert args.random_seed is None
    assert (args.low, args.high) == (0.0, 1.0) and args.weight_seeds == weight_seeds(5, 2)
