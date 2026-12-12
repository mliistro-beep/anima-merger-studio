"""`generate --merge`: the command line of the temporary merge (nothing here starts a run)."""

from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_generate_help import generate_description
from anima_merger.cli_help import methods_block
from anima_merger.core.methods_registry import METHODS

PROMPT = ("--prompt", "a cat")
MERGE = ("generate", "--merge", "a.safetensors", "b.safetensors", *PROMPT)


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as stop:
        cli._parse(list(argv))
    assert stop.value.code == 2
    return capsys.readouterr().err


def test_the_sources_are_read_in_order_and_the_defaults_are_those_of_merge() -> None:
    args = cli._parse([*MERGE, "--weights", "global=0.5"])

    assert args.merge == [Path("a.safetensors"), Path("b.safetensors")]
    assert args.model is None
    assert (args.method, args.new_blocks, args.weights) == ("weighted_sum", "keep_a", "global=0.5")


def test_every_merge_option_is_read_with_its_type() -> None:
    args = cli._parse(
        [
            "generate", "--merge", "a.safetensors", "b.safetensors", "c.safetensors", *PROMPT,
            "--method", "add_difference", "--random-seed", "5", "--low", "0.2", "--high", "0.9",
            "--new-blocks", "from_source",
        ]
    )  # fmt: skip

    assert args.method == "add_difference"
    assert (args.random_seed, args.low, args.high) == (5, 0.2, 0.9)
    assert args.new_blocks == "from_source"
    assert len(args.merge) == 3


def test_a_preset_is_one_of_the_presets_of_merge(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli._parse([*MERGE, "--preset", "ramp_up"]).preset == "ramp_up"
    assert "ramp_down" in usage_error(capsys, *MERGE, "--preset", "nope")


def test_the_model_and_a_merge_cannot_be_given_together(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *MERGE, "--model", "m.safetensors", "--weights", "global=1")
    assert "--merge" in err and "not allowed with" in err


def test_one_of_the_model_and_a_merge_is_required(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, "generate", *PROMPT)
    assert "--model" in err and "--merge" in err and "required" in err


@pytest.mark.parametrize(
    "extra",
    [
        ("--method", "slerp"),
        ("--weights", "global=0.5"),
        ("--preset", "flat"),
        ("--random-seed", "3"),
        ("--low", "0.1"),
        ("--high", "0.9"),
        ("--new-blocks", "keep_a"),
    ],
)
def test_merge_options_without_a_merge_say_what_to_do(
    capsys: pytest.CaptureFixture[str], extra: tuple[str, ...]
) -> None:
    err = usage_error(capsys, "generate", "--model", "m.safetensors", *PROMPT, *extra)

    assert extra[0] in err
    assert "only makes sense with --merge" in err and "Add --merge" in err and "drop" in err


def test_the_weights_options_exclude_each_other(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *MERGE, "--weights", "global=1", "--preset", "flat")
    assert "not allowed with" in err


def test_too_few_sources_for_the_method_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(
        capsys, "generate", "--merge", "a.safetensors", *PROMPT, "--weights", "global=1"
    )
    assert "takes exactly 2 models" in err and "1 were given" in err


def test_three_sources_need_a_method_for_three(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(
        capsys, "generate", "--merge", "a", "b", "c", *PROMPT, "--weights", "global=1"
    )
    assert "weighted_sum takes exactly 2 models" in err and "3 were given" in err


def test_a_method_that_needs_weights_asks_for_them(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *MERGE)
    assert "needs weights" in err and "--preset" in err


def test_an_automatic_method_needs_no_weights() -> None:
    args = cli._parse([*MERGE, "--method", "cosine_a"])
    assert args.method == "cosine_a" and args.weights is None


def test_low_and_high_need_a_preset_or_a_random_seed(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, *MERGE, "--weights", "global=1", "--low", "0.1")
    assert "--low and --high only make sense together with --preset or --random-seed" in err


def test_the_help_explains_the_merge() -> None:
    text = " ".join(generate_description().split())

    assert " ".join(methods_block().split()) in text
    for phrase in (
        "--merge",
        "is not saved",
        "anima-merger merge",
        "16 to 27 seconds",
        "no more RAM than one model",
        "probabile",
        "instead of --model",
    ):
        assert phrase in text, phrase
    assert all(name in text for name in METHODS)


def test_weights_before_the_first_lora_are_the_weights_of_the_merge() -> None:
    args = cli._parse(
        [*MERGE, "--weights", "global=0.5", "--lora", "x.safetensors", "--strength", "0.5"]
    )

    assert args.weights == "global=0.5"
    assert args.lora_groups[0].strength == 0.5


def test_weights_after_a_lora_are_a_usage_error_that_says_what_the_rule_is(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for after in (
        ["--lora", "x.safetensors", "--weights", "global=0.5"],
        ["--lora", "x.safetensors", "--strength", "0.5", "--weights", "global=0.5"],
        ["--lora", "x.safetensors", "--lora", "y.safetensors", "--weights", "global=0.5"],
    ):
        err = " ".join(usage_error(capsys, *MERGE, *after).split())

        assert "--weights comes after a --lora" in err
        assert "only takes --strength" in err
        assert "weights of --merge" in err and "before the first --lora" in err


def test_the_help_of_weights_states_the_rule(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli._parse(["generate", "--help"])

    text = " ".join(capsys.readouterr().out.split())
    assert "write it before the first --lora" in text


MERGE_COMMAND = ("merge", "a.safetensors", "b.safetensors", "--out", "o.safetensors")
BIGGEST_SEED = 2**63 - 1


@pytest.mark.parametrize("command", [MERGE_COMMAND, MERGE])
def test_the_biggest_random_seed_is_read_and_a_bigger_one_is_a_usage_error_with_the_range(
    capsys: pytest.CaptureFixture[str], command: tuple[str, ...]
) -> None:
    assert cli._parse([*command, "--random-seed", str(BIGGEST_SEED)]).random_seed == BIGGEST_SEED

    err = " ".join(usage_error(capsys, *command, "--random-seed", str(2**63)).split())

    assert "--random-seed" in err and "0 to 9223372036854775807" in err


@pytest.mark.parametrize("command", [MERGE_COMMAND, MERGE])
def test_the_help_of_random_seed_states_the_limit(
    capsys: pytest.CaptureFixture[str], command: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit):
        cli._parse([command[0], "--help"])

    assert "9223372036854775807" in " ".join(capsys.readouterr().out.split())


def test_the_limit_of_the_seed_is_one_constant_shared_by_the_parser_and_the_request() -> None:
    from anima_merger.core.source_limits import MAX_RANDOM_SEED
    from anima_merger.preview.request import MAX_MERGE_SEED

    assert MAX_RANDOM_SEED == MAX_MERGE_SEED == BIGGEST_SEED


def test_a_random_seed_that_is_not_a_whole_number_is_still_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, *MERGE_COMMAND, "--random-seed", "1.5")

    assert "--random-seed" in err and "whole number" in err
