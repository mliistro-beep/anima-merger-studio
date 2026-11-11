"""The arguments of `anima-merger lora-merge`: per-LoRA groups, mode and rank rules."""

from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_lora_groups import LoraGroup
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.core.source_limits import MAX_BAKE_LORAS, MAX_MERGE_LORAS


def parse(*argv: str) -> object:
    return cli._parse(["lora-merge", "--out", "o.safetensors", *argv])


def usage_error(capsys: pytest.CaptureFixture[str], *argv: str) -> str:
    with pytest.raises(SystemExit) as caught:
        parse(*argv)
    assert caught.value.code == 2
    return capsys.readouterr().err


def groups_of(*argv: str) -> tuple[LoraGroup, ...]:
    args = parse(*argv)
    groups: tuple[LoraGroup, ...] = args.lora_groups  # type: ignore[attr-defined]
    return groups


def test_the_options_belong_to_the_lora_before_them() -> None:
    groups = groups_of(
        "--lora", "a.safetensors", "--strength", "0.4", "--weights", "global=0.5",
        "--lora", "b.safetensors", "--source-blocks", "28", "--strength", "-0.25",
    )  # fmt: skip
    assert groups == (
        LoraGroup(Path("a.safetensors"), strength=0.4, weights="global=0.5"),
        LoraGroup(Path("b.safetensors"), strength=-0.25, source_blocks=28),
    )


def test_the_defaults_are_concat_merged_kohya_keep_and_hashing_on() -> None:
    args = parse("--lora", "a.safetensors")
    assert args.mode == "concat" and args.rank is None  # type: ignore[attr-defined]
    assert args.metadata == "merged" and args.format == "kohya"  # type: ignore[attr-defined]
    assert args.precision == "keep"  # type: ignore[attr-defined]
    assert not args.no_te and not args.no_hash and not args.check  # type: ignore[attr-defined]


def test_every_option_is_read() -> None:
    args = parse(
        "--lora", "a.safetensors", "--mode", "svd", "--rank", "16", "--no-te",
        "--metadata", "all", "--format", "peft", "--precision", "bf16", "--no-hash", "--check",
    )  # fmt: skip
    assert (args.mode, args.rank, args.no_te) == ("svd", 16, True)  # type: ignore[attr-defined]
    assert (args.metadata, args.format, args.precision) == ("all", "peft", "bf16")  # type: ignore[attr-defined]
    assert args.no_hash and args.check  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("option", "value"),
    [("--strength", "0.5"), ("--weights", "global=0.5"), ("--source-blocks", "28")],
)
def test_an_option_before_the_first_lora_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], option: str, value: str
) -> None:
    err = usage_error(capsys, option, value, "--lora", "a.safetensors")
    assert f"{option} comes before any --lora" in err


def test_an_option_given_twice_for_one_lora_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", "--strength", "1", "--strength", "2")
    assert "--strength was given twice for the LoRA 'a.safetensors'" in err


def test_no_lora_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert "Add at least one: --lora FILE" in usage_error(capsys)


def test_the_limit_is_26_and_the_message_talks_about_merging(
    capsys: pytest.CaptureFixture[str],
) -> None:
    many = [arg for n in range(MAX_MERGE_LORAS + 1) for arg in ("--lora", f"l{n}.safetensors")]
    err = usage_error(capsys, *many)
    assert f"{MAX_MERGE_LORAS + 1} LoRAs were given, but a merge records at most 26" in err
    assert "Merge them in two steps, or remove some" in err
    assert len(groups_of(*many[: 2 * MAX_MERGE_LORAS])) == 26


def test_bake_keeps_its_own_limit_and_message(capsys: pytest.CaptureFixture[str]) -> None:
    many = [arg for n in range(MAX_BAKE_LORAS + 1) for arg in ("--lora", f"l{n}.safetensors")]
    with pytest.raises(SystemExit):
        cli._parse(["bake", "c.safetensors", "--out", "o.safetensors", *many])
    err = capsys.readouterr().err
    assert "26 LoRAs were given, but a bake records at most 25" in err
    assert "Bake them in two steps (the result of the first is the checkpoint" in err


def test_the_lora_help_of_each_command_names_its_limit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for command, limit in (("bake", 25), ("lora-merge", 26)):
        with pytest.raises(SystemExit):
            cli._parse([command, "--help"])
        text = " ".join(capsys.readouterr().out.split())
        assert f"Repeat --lora for more (up to {limit})" in text


def test_rank_with_the_default_concat_mode_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", "--rank", "8")
    assert "--rank only applies with --mode svd" in err
    assert "Add --mode svd" in err and "remove --rank" in err


def test_rank_with_explicit_concat_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", "--mode", "concat", "--rank", "8")
    assert "--rank only applies with --mode svd" in err


def test_svd_without_rank_is_a_usage_error_that_says_what_to_add(
    capsys: pytest.CaptureFixture[str],
) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", "--mode", "svd")
    assert "--mode svd needs --rank N" in err and f"1 to {MAX_LORA_RANK}" in err


@pytest.mark.parametrize("bad", ["0", "-3", str(MAX_LORA_RANK + 1), "x", "2.5", ""])
def test_a_rank_outside_the_range_is_a_usage_error(
    capsys: pytest.CaptureFixture[str], bad: str
) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", "--mode", "svd", "--rank", bad)
    assert "argument --rank" in err


@pytest.mark.parametrize("good", ["1", str(MAX_LORA_RANK)])
def test_the_ends_of_the_rank_range_are_accepted(good: str) -> None:
    args = parse("--lora", "a.safetensors", "--mode", "svd", "--rank", good)
    assert args.rank == int(good)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "bad",
    [
        ("--mode", "avg"),
        ("--metadata", "none"),
        ("--format", "diffusers"),
        ("--precision", "fp8"),
    ],
)
def test_choices_are_closed_and_fp8_is_not_offered(
    capsys: pytest.CaptureFixture[str], bad: tuple[str, str]
) -> None:
    err = usage_error(capsys, "--lora", "a.safetensors", *bad)
    assert f"argument {bad[0]}: invalid choice" in err


def test_a_missing_out_is_a_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["lora-merge", "--lora", "a.safetensors"]) == 2
    assert "--out" in capsys.readouterr().err


def test_the_choice_tuples_match_the_core_enums() -> None:
    from anima_merger.cli_lora_merge_parser import MERGE_MODES, METADATA_MODES
    from anima_merger.core.lora_merge_request import MergeMode, MetadataMode

    assert tuple(m.value for m in MergeMode) == MERGE_MODES
    assert tuple(m.value for m in MetadataMode) == METADATA_MODES
