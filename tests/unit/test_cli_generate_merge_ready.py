"""The ready `merge` line of `generate --merge`, parsed back with the real `merge` parser."""

import shlex
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli_generate_merge_text import ready_merge_command
from anima_merger.preview.request import MergeUse

A = Path("/models/a.safetensors")
B = Path("/models/b.safetensors")


def parsed(use: MergeUse) -> object:
    line = ready_merge_command(use)
    assert line is not None
    words = shlex.split(line)
    assert words[:2] == ["anima-merger", "merge"]
    return cli._parse(words[1:])


def test_the_line_asks_for_bf16_because_the_image_is_made_in_bf16() -> None:
    use = MergeUse(sources=(A, B), method="slerp", weights="global=0.5", new_blocks="from_source")

    args = parsed(use)

    assert args.precision == "bf16"  # type: ignore[attr-defined]
    assert (args.method, args.weights, args.new_blocks) == (  # type: ignore[attr-defined]
        "slerp",
        "global=0.5",
        "from_source",
    )
    assert args.models == [A, B]  # type: ignore[attr-defined]


@pytest.mark.parametrize("weights", ["-1,2", "-0.5", "global=-0.5 blocks.0-3=2", "a'b"])
def test_weights_are_written_in_the_option_equals_form_so_a_dash_is_no_option(
    weights: str,
) -> None:
    use = MergeUse(sources=(A, B), method="weighted_sum", weights=weights)

    line = ready_merge_command(use)
    args = parsed(use)

    assert line is not None and "--weights=" in line
    assert args.weights == weights  # type: ignore[attr-defined]


def test_a_preset_or_a_seed_with_bounds_is_carried_too() -> None:
    use = MergeUse(sources=(A, B), method="weighted_sum", random_seed=7, low=0.1, high=0.9)

    args = parsed(use)

    assert (args.random_seed, args.low, args.high) == (7, 0.1, 0.9)  # type: ignore[attr-defined]
