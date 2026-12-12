"""A temporary merge from the Merge page, as the Preview page uses it."""

from pathlib import Path

import pytest

from anima_merger.viewmodel.merge_form import InvalidMergeForm, MergeForm, WeightsSource
from anima_merger.viewmodel.preview_merge import (
    merge_parts,
    merge_stem,
    merge_summary,
    temporary_merge,
    weight_flags,
)

TWO = ("/m/a.safetensors", "/m/b.safetensors")


def form(**values: object) -> MergeForm:
    base = MergeForm(model_a=TWO[0], model_b=TWO[1], out="/o/merged.safetensors", precision="bf16")
    return MergeForm(**{**base.__dict__, **values})


def test_a_preset_merge_gives_its_models_method_and_weights_not_the_output() -> None:
    merge = temporary_merge(form(preset="ramp_up", high="0.8"))

    options, lists = merge_parts(merge)

    assert lists == (("--merge", (Path(TWO[0]), Path(TWO[1]))),)
    assert ("--method", "weighted_sum") in options and ("--preset", "ramp_up") in options
    assert ("--high", "0.8") in options
    assert not any(isinstance(o, tuple) and o[0] in ("--out", "--precision") for o in options)
    assert weight_flags(merge) == ("--preset",)


def test_manual_and_random_weights_and_new_blocks() -> None:
    manual = temporary_merge(form(source=WeightsSource.MANUAL, weights_text="global=0.3"))
    random = temporary_merge(
        form(source=WeightsSource.RANDOM, seed="42", low="0.2", new_blocks="from_source")
    )

    assert ("--weights", "global=0.3") in merge_parts(manual)[0]
    options = merge_parts(random)[0]
    assert ("--random-seed", "42") in options and ("--new-blocks", "from_source") in options
    assert weight_flags(random) == ("--random-seed",)


def test_an_automatic_method_needs_no_weights() -> None:
    merge = temporary_merge(form(model_c="/m/c.safetensors", method="model_stock"))

    assert ("--method", "model_stock") in merge_parts(merge)[0]
    assert weight_flags(merge) == ()


@pytest.mark.parametrize(
    ("values", "words"),
    [
        ({"model_b": ""}, "2"),
        ({"preset": ""}, "weights"),
        ({"source": WeightsSource.RANDOM, "seed": "x"}, "seed"),
    ],
)
def test_a_merge_that_cannot_be_made_says_why(values: dict[str, object], words: str) -> None:
    with pytest.raises(InvalidMergeForm, match=words):
        temporary_merge(form(**values))


def test_the_summary_and_the_name_of_the_files() -> None:
    merge = temporary_merge(form(preset="ramp_up"))

    summary = merge_summary(merge)

    assert "a.safetensors + b.safetensors" in summary and "ramp_up" in summary
    assert "weighted_sum" in summary or "Weighted sum" in summary
    assert merge_stem(merge) == "merge_a"


def test_the_summary_names_each_way_of_giving_the_weights() -> None:
    manual = temporary_merge(form(source=WeightsSource.MANUAL, weights_text="global=0.3"))
    random = temporary_merge(form(source=WeightsSource.RANDOM, seed="42"))
    automatic = temporary_merge(form(model_c="/m/c.safetensors", method="model_stock"))

    assert "global=0.3" in merge_summary(manual)
    assert "seed 42" in merge_summary(random)
    assert "automatic" in merge_summary(automatic)


def test_the_summary_shortens_long_weights() -> None:
    text = "global=0.3," + ",".join(f"block.{number}=0.123" for number in range(400))
    merge = temporary_merge(form(source=WeightsSource.MANUAL, weights_text=text))

    summary = merge_summary(merge)

    assert "global=0.3" in summary and "..." in summary and len(summary) < 250


def test_the_summary_puts_weights_of_several_lines_on_one() -> None:
    merge = temporary_merge(form(source=WeightsSource.MANUAL, weights_text="global=0.3\nblock.0=1"))

    assert "global=0.3 block.0=1" in merge_summary(merge)
