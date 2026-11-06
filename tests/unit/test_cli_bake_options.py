"""The per-LoRA options of `anima-merger bake`: every option belongs to the --lora before it."""

from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_bake_parser import LoraGroup
from anima_merger.core.source_limits import MAX_BAKE_LORAS


def parsed(*argv: str) -> tuple[LoraGroup, ...]:
    args = cli._parse(["bake", "ckpt.safetensors", "--out", "o.safetensors", *argv])
    groups: tuple[LoraGroup, ...] = args.lora_groups
    return groups


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as caught:
        parsed(*argv)
    assert caught.value.code == 2
    return capsys.readouterr().err


def test_a_lora_alone_has_no_option_set() -> None:
    assert parsed("--lora", "a.safetensors") == (LoraGroup(Path("a.safetensors")),)


def test_the_options_belong_to_the_lora_before_them() -> None:
    groups = parsed(
        "--lora", "a.safetensors", "--strength", "0.8", "--weights", "global=0.5",
        "--lora", "b.safetensors", "--source-blocks", "28", "--strength", "-0.25",
        "--lora", "c.safetensors",
    )  # fmt: skip
    assert groups == (
        LoraGroup(Path("a.safetensors"), strength=0.8, weights="global=0.5"),
        LoraGroup(Path("b.safetensors"), strength=-0.25, source_blocks=28),
        LoraGroup(Path("c.safetensors")),
    )


def test_the_groups_are_immutable() -> None:
    (group,) = parsed("--lora", "a.safetensors")
    with pytest.raises(AttributeError):
        group.strength = 2.0  # type: ignore[misc]


@pytest.mark.parametrize(
    ("option", "value"),
    [("--strength", "0.5"), ("--weights", "global=0.5"), ("--source-blocks", "28")],
)
def test_an_option_before_the_first_lora_is_a_usage_error_that_says_where_to_put_it(
    capsys: pytest.CaptureFixture[str], option: str, value: str
) -> None:
    err = usage_error(capsys, option, value, "--lora", "a.safetensors")
    assert f"{option} comes before any --lora" in err
    assert f"Put {option} after the --lora it belongs to" in err


@pytest.mark.parametrize(
    ("option", "first", "second"),
    [
        ("--strength", "0.5", "0.6"),
        ("--weights", "global=0.5", "global=0.6"),
        ("--source-blocks", "28", "40"),
    ],
)
def test_an_option_given_twice_for_one_lora_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], option: str, first: str, second: str
) -> None:
    err = usage_error(
        capsys, "--lora", "a.safetensors", option, first, option, second, "--lora", "b.safetensors"
    )
    assert f"{option} was given twice for the LoRA 'a.safetensors'" in err
    assert "after that LoRA's --lora" in err


def test_the_same_option_may_be_given_to_each_lora() -> None:
    groups = parsed("--lora", "a.safetensors", "--strength", "1", "--lora", "b.safetensors",
                    "--strength", "2")  # fmt: skip
    assert [g.strength for g in groups] == [1.0, 2.0]


@pytest.mark.parametrize("bad", ["abc", "nan", "inf", ""])
def test_a_strength_that_is_not_a_finite_number_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], bad: str
) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", "--strength", bad)
    assert "not a finite number" in err and "argument --strength" in err


def test_a_minus_infinity_strength_is_a_usage_error_too(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert "argument --strength" in usage_error(capsys, "--lora", "a", "--strength", "-inf")


@pytest.mark.parametrize("bad", ["x", "28.5", ""])
def test_source_blocks_must_be_a_whole_number(capsys: pytest.CaptureFixture[str], bad: str) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", "--source-blocks", bad)
    assert "argument --source-blocks" in err


def test_no_lora_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert "Add at least one: --lora FILE" in usage_error(capsys)


def test_too_many_loras_is_a_usage_error_that_says_how_many_fit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    many = [arg for n in range(MAX_BAKE_LORAS + 1) for arg in ("--lora", f"l{n}.safetensors")]
    err = usage_error(capsys, *many)
    assert f"{MAX_BAKE_LORAS + 1} LoRAs were given" in err
    assert f"at most {MAX_BAKE_LORAS}" in err and "two steps" in err
    assert len(parsed(*many[: 2 * MAX_BAKE_LORAS])) == MAX_BAKE_LORAS


def test_a_missing_out_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["bake", "c.safetensors", "--lora", "a.safetensors"]) == 2
    assert "--out" in capsys.readouterr().err
