"""The `fix_conflict` suggestion: when a pair collides, offer the conflict fix."""

import json
from pathlib import Path

import pytest

from anima_merger.core.compat_export import compat_document
from anima_merger.core.compat_types import CompatReport, Light, Suggestion
from anima_merger.core.compat_verdict import FIX_MAX_COSINE
from anima_merger.core.safety_types import Reliability
from tests.synthetic import LoraModule
from tests.unit.compat_helpers import (
    Factors,
    factors_lora,
    only_pair,
    pattern_fn,
    random_fn,
    run,
    run_paths,
)
from tests.unit.lora_merge_helpers import entry
from tests.unit.test_compat_advice import collide_in, of_kind


def fixes(report: CompatReport) -> list[Suggestion]:
    return of_kind(report, "fix_conflict")


def colliding_in(tmp_path: Path, blocks: range) -> tuple[Path, Path]:
    fn_a, fn_b = collide_in(blocks)
    return (
        factors_lora(tmp_path, "a.safetensors", fn_a),
        factors_lora(tmp_path, "b.safetensors", fn_b),
    )


def test_a_colliding_pair_gets_a_fix_suggestion_for_the_second_lora(tmp_path: Path) -> None:
    report = run_paths(*colliding_in(tmp_path, range(14, 19)))
    (suggestion,) = fixes(report)
    assert (suggestion.lora, suggestion.other) == (1, 0)
    assert suggestion.reliability is Reliability.TO_VERIFY
    assert suggestion.strength is None
    assert "b.safetensors (LoRA 2)" in suggestion.text
    assert "a.safetensors (LoRA 1)" in suggestion.text
    assert "blocks 14-18" in suggestion.text


def test_the_text_is_a_prediction_with_what_the_default_settings_give(tmp_path: Path) -> None:
    (suggestion,) = fixes(run_paths(*colliding_in(tmp_path, range(14, 19))))
    text = suggestion.text
    assert "measured on the weights" not in text
    assert "default settings (output side, full amount, every direction)" in text
    assert "cosine goes to 0 and the overlap to about 0 in the corrected modules" in text
    assert "the report of compat-fix measures it" in text
    assert "That the images improve is to verify on Anima" in text
    assert "compat-fix" in text


def test_the_text_says_how_to_keep_the_other_lora_instead(tmp_path: Path) -> None:
    (suggestion,) = fixes(run_paths(*colliding_in(tmp_path, range(14, 19))))
    assert "swap --keep and --fix" in suggestion.text


def test_the_text_says_strengths_and_weights_are_not_part_of_the_fix(tmp_path: Path) -> None:
    (suggestion,) = fixes(run_paths(*colliding_in(tmp_path, range(14, 19))))
    assert "strengths and block weights given to compat are not part of the fix" in suggestion.text
    assert "you still apply strengths and weights when you use the result" in suggestion.text


def test_a_pair_check_does_not_say_the_fixed_loras_may_collide(tmp_path: Path) -> None:
    (suggestion,) = fixes(run_paths(*colliding_in(tmp_path, range(14, 19))))
    assert "Each line" not in suggestion.text


def triple_in_blocks(tmp_path: Path) -> list[Path]:
    """Three LoRAs that are the same in blocks 14-18 and unrelated elsewhere."""
    same = pattern_fn([0, 1], [0, 1])
    others = (pattern_fn([0, 1], [0, 1]), pattern_fn([2, 3], [2, 3]), pattern_fn([4, 5], [0, 1]))

    def make(index: int) -> object:
        def fn(module: LoraModule) -> Factors:
            inside = int(module.path.split(".")[1]) in range(14, 19)
            return (same if inside else others[index])(module)

        return fn

    return [
        factors_lora(tmp_path, f"{name}.safetensors", make(n))  # type: ignore[arg-type]
        for n, name in enumerate("abc")
    ]


def test_every_colliding_pair_of_three_gets_its_own_suggestion_for_its_second_lora(
    tmp_path: Path,
) -> None:
    report = run_paths(*triple_in_blocks(tmp_path))
    assert {(s.lora, s.other) for s in fixes(report)} == {(1, 0), (2, 0), (2, 1)}


def test_with_three_loras_each_line_fixes_one_pair_and_the_fixed_ones_may_collide(
    tmp_path: Path,
) -> None:
    report = run_paths(*triple_in_blocks(tmp_path))
    for suggestion in fixes(report):
        assert "Each line of this kind fixes one pair" in suggestion.text
        assert "fixed LoRAs may still collide with each other" in suggestion.text
        assert "measure again with compat" in suggestion.text


def test_a_collision_only_in_some_blocks_gets_the_suggestion_too(tmp_path: Path) -> None:
    report = run_paths(*colliding_in(tmp_path, range(14, 19)))
    assert of_kind(report, "limit_blocks")
    assert fixes(report)


def test_the_lora_to_fix_is_always_the_second_even_when_lower_strength_picks_the_first(
    tmp_path: Path,
) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run([entry(a, 1.0), entry(b, 1.8)])
    (lower,) = of_kind(report, "lower_strength")
    (limit,) = of_kind(report, "limit_blocks")
    (fix,) = fixes(report)
    assert (lower.lora, limit.lora) == (0, 1)
    assert (fix.lora, fix.other) == (1, 0)
    assert "writes b.safetensors (LoRA 2) again" in fix.text


def test_fix_conflict_comes_together_with_limit_blocks_and_distinct_triggers(
    tmp_path: Path,
) -> None:
    from tests.unit.compat_cli_helpers import tagged_metadata

    fn_a, fn_b = collide_in(range(14, 19))
    meta = tagged_metadata("zed")
    a = factors_lora(tmp_path, "zed-a.safetensors", fn_a, metadata=meta)
    b = factors_lora(tmp_path, "zed-b.safetensors", fn_b, metadata=meta)
    report = run_paths(a, b)
    kinds = [s.kind for s in report.suggestions]
    assert "limit_blocks" in kinds and "fix_conflict" in kinds
    picked = [s for s in report.suggestions if s.kind != "lower_strength"]
    assert all((s.lora, s.other) == (1, 0) for s in picked)


def test_a_green_pair_gets_no_fix_suggestion(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([2, 3], [2, 3]))
    report = run_paths(a, b)
    assert only_pair(report).light is Light.GREEN
    assert fixes(report) == []


def test_no_fix_suggestion_for_two_loras_made_for_different_generations(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), blocks=28)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1), blocks=40)
    report = run_paths(a, b)
    assert report.light is not Light.GREEN
    assert fixes(report) == []


def test_the_threshold_is_a_cosine_of_one_half() -> None:
    assert FIX_MAX_COSINE == 0.5


def test_a_pair_whose_total_cosine_is_just_under_the_threshold_gets_the_suggestion(
    tmp_path: Path,
) -> None:
    report = run_paths(*colliding_in(tmp_path, range(0, 13)))
    cosine = only_pair(report).total.cosine
    assert cosine is not None and cosine == pytest.approx(13 / 28, abs=0.01)
    assert cosine <= FIX_MAX_COSINE
    assert len(fixes(report)) == 1


def test_a_pair_whose_total_cosine_is_just_over_the_threshold_gets_no_suggestion(
    tmp_path: Path,
) -> None:
    report = run_paths(*colliding_in(tmp_path, range(0, 15)))
    cosine = only_pair(report).total.cosine
    assert cosine is not None and cosine == pytest.approx(15 / 28, abs=0.01)
    assert cosine > FIX_MAX_COSINE
    assert report.light is not Light.GREEN
    assert fixes(report) == []


def test_two_identical_loras_get_no_fix_suggestion(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1))
    report = run_paths(a, b)
    assert report.light is Light.RED
    assert fixes(report) == []


def test_the_suggestion_is_in_the_json_document(tmp_path: Path) -> None:
    document = json.loads(
        json.dumps(compat_document(run_paths(*colliding_in(tmp_path, range(14, 19)))))
    )
    (item,) = [s for s in document["suggestions"] if s["kind"] == "fix_conflict"]
    assert (item["lora"], item["other"]) == (1, 0)
    assert item["reliability"] == "to_verify"
    assert "to verify on Anima" in item["text"]
