"""Suggestions: lower a strength, limit a LoRA to other blocks, use distinct trigger words."""

import json
from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_advice import ratio_after_scaling, safe_scale
from anima_merger.core.compat_types import CompatReport, Light, Suggestion
from anima_merger.core.safety_types import Reliability
from anima_merger.core.weights import BlockWeights
from anima_merger.core.weights_text import parse_weights
from tests.synthetic import LoraModule
from tests.unit.compat_helpers import (
    FactorFn,
    Factors,
    factors_lora,
    only_pair,
    pattern_fn,
    random_fn,
    run,
    run_paths,
)
from tests.unit.lora_merge_helpers import entry

PROFILE = build_profile(GENERATIONS[28])


def of_kind(report: CompatReport, kind: str) -> list[Suggestion]:
    return [s for s in report.suggestions if s.kind == kind]


def test_the_ratio_after_scaling_matches_the_closed_forms() -> None:
    assert ratio_after_scaling(1.0, 1.0, 1.0, 1.0) == pytest.approx(2.0)
    assert ratio_after_scaling(1.0, 1.0, 0.0, 1.0) == pytest.approx(2**0.5)
    assert ratio_after_scaling(0.0, 0.0, 0.0, 1.0) == 1.0


def test_the_safe_scale_is_the_whole_strength_when_the_ratio_is_already_low() -> None:
    assert safe_scale(1.0, 1.0, 0.0, 1.5) == 1.0


def test_the_safe_scale_of_identical_updates_is_just_under_one_half() -> None:
    scale = safe_scale(1.0, 1.0, 1.0, 1.5)
    assert 0.499 < scale <= 0.5
    assert ratio_after_scaling(1.0, 1.0, 1.0, scale) < 1.5


def test_a_too_strong_pair_gets_a_lower_strength_that_brings_the_ratio_under_the_limit(
    tmp_path: Path,
) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1))
    report = run_paths(a, b)
    (suggestion,) = of_kind(report, "lower_strength")
    assert (suggestion.lora, suggestion.other) == (1, 0)
    assert suggestion.strength == 0.49
    assert suggestion.reliability is Reliability.PROBABLE
    assert "b.safetensors (LoRA 2) from 1 to 0.49" in suggestion.text
    again = only_pair(run([entry(a), entry(b, suggestion.strength)]))
    assert again.total.strength_ratio is not None and again.total.strength_ratio < 1.5


@pytest.mark.parametrize("strength_b", [0.7, 1.0, 1.6, -1.0])
def test_the_lowered_strength_always_brings_a_correlated_pair_under_the_limit(
    tmp_path: Path, strength_b: float
) -> None:
    mixed = random_fn(2, rank=2)
    base = random_fn(1, rank=2)

    def b_fn(module: LoraModule) -> Factors:
        import torch

        down_a, up_a = base(module)
        down_n, up_n = mixed(module)
        return torch.cat([down_a, 0.4 * down_n]), torch.cat([up_a, up_n], dim=1)

    a = factors_lora(tmp_path, "a.safetensors", base)
    b = factors_lora(tmp_path, "b.safetensors", b_fn)
    paths, strengths = [a, b], [1.0, strength_b]
    first = run([entry(p, s) for p, s in zip(paths, strengths, strict=True)])
    ratio = only_pair(first).total.strength_ratio
    assert ratio is not None
    found = [s for s in of_kind(first, "lower_strength") if s.strength is not None]
    if ratio < 1.5 and not found:
        return
    (suggestion,) = found
    assert suggestion.strength is not None
    assert 0.0 <= abs(suggestion.strength) <= abs(strengths[suggestion.lora])
    strengths[suggestion.lora] = suggestion.strength
    again = only_pair(run([entry(p, s) for p, s in zip(paths, strengths, strict=True)]))
    assert again.total.strength_ratio is not None and again.total.strength_ratio < 1.5


def test_a_pair_with_a_low_ratio_gets_no_strength_suggestion(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([2, 3], [2, 3]))
    assert run_paths(a, b).suggestions == ()


def collide_in(blocks: range) -> tuple[FactorFn, FactorFn]:
    same, orth = pattern_fn([0, 1], [0, 1]), pattern_fn([2, 3], [2, 3])

    def b(module: LoraModule) -> Factors:
        return (same if int(module.path.split(".")[1]) in blocks else orth)(module)

    return same, b


def test_a_collision_in_some_blocks_gets_ready_block_weights_for_b(tmp_path: Path) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run_paths(a, b)
    (suggestion,) = of_kind(report, "limit_blocks")
    assert (suggestion.lora, suggestion.other) == (1, 0)
    assert suggestion.blocks == (14, 15, 16, 17, 18)
    assert suggestion.reliability is Reliability.TO_VERIFY
    assert "blocks 14-18" in suggestion.text
    assert suggestion.weights_text is not None
    assert suggestion.weights_text in suggestion.text
    weights = parse_weights(PROFILE, suggestion.weights_text)
    assert weights.weight_for("blocks.16.self_attn.q_proj.weight") == 0.0
    assert weights.weight_for("blocks.14.mlp.layer1.weight") == 0.0
    assert weights.weight_for("blocks.13.self_attn.q_proj.weight") == 1.0
    assert weights.weight_for("blocks.19.self_attn.q_proj.weight") == 1.0
    # B with those weights no longer collides
    fixed = only_pair(run([entry(a), entry(b, 1.0, weights)]))
    assert fixed.light.value == "green"


def test_the_suggested_weights_keep_the_other_weights_of_b(tmp_path: Path) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    own = BlockWeights(PROFILE).with_block(3, 0.5)
    report = run([entry(a), entry(b, 1.0, own)])
    (suggestion,) = of_kind(report, "limit_blocks")
    assert suggestion.weights_text is not None
    weights = parse_weights(PROFILE, suggestion.weights_text)
    assert weights.weight_for("blocks.3.mlp.layer2.weight") == 0.5
    assert weights.weight_for("blocks.15.mlp.layer2.weight") == 0.0


def test_the_suggested_weights_fall_back_to_single_blocks_when_ranges_would_overlap(
    tmp_path: Path,
) -> None:
    fn_a, fn_b = collide_in(range(14, 19))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    own = BlockWeights(PROFILE).with_range(18, 22, 0.8)
    (suggestion,) = of_kind(run([entry(a), entry(b, 1.0, own)]), "limit_blocks")
    assert suggestion.weights_text is not None
    weights = parse_weights(PROFILE, suggestion.weights_text)
    for block in range(14, 19):
        assert weights.weight_for(f"blocks.{block}.mlp.layer2.weight") == 0.0
    assert weights.weight_for("blocks.19.mlp.layer2.weight") == 0.8


def test_no_blocks_suggestion_when_nothing_of_b_would_be_left(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1))
    assert of_kind(run_paths(a, b), "limit_blocks") == []


def tagged(tag: str) -> dict[str, str]:
    return {
        "ss_tag_frequency": json.dumps({"10_x": {tag: 50, "1girl": 50}}),
        "ss_dataset_dirs": json.dumps({"10_x": {"n_repeats": 10, "img_count": 50}}),
    }


def test_the_same_trigger_and_overlapping_prompt_reading_suggest_distinct_triggers(
    tmp_path: Path,
) -> None:
    same = pattern_fn([0, 1], [0, 1])
    a = factors_lora(tmp_path, "mychar_a.safetensors", same, metadata=tagged("mychar"))
    b = factors_lora(
        tmp_path, "mychar_b.safetensors", pattern_fn([0, 1], [2, 3]), metadata=tagged("mychar")
    )
    (suggestion,) = of_kind(run_paths(a, b), "distinct_triggers")
    assert "'mychar'" in suggestion.text and "distinct trigger words" in suggestion.text
    assert suggestion.reliability is Reliability.TO_VERIFY


def test_the_same_trigger_without_overlap_in_k_and_v_suggests_nothing(tmp_path: Path) -> None:
    a = factors_lora(
        tmp_path, "mychar_a.safetensors", pattern_fn([0, 1], [0, 1]), metadata=tagged("mychar")
    )
    b = factors_lora(
        tmp_path, "mychar_b.safetensors", pattern_fn([2, 3], [2, 3]), metadata=tagged("mychar")
    )
    assert of_kind(run_paths(a, b), "distinct_triggers") == []


def test_overlapping_prompt_reading_without_a_shared_trigger_suggests_nothing(
    tmp_path: Path,
) -> None:
    a = factors_lora(
        tmp_path, "mychar_a.safetensors", pattern_fn([0, 1], [0, 1]), metadata=tagged("mychar")
    )
    b = factors_lora(
        tmp_path, "other_b.safetensors", pattern_fn([0, 1], [2, 3]), metadata=tagged("other")
    )
    assert of_kind(run_paths(a, b), "distinct_triggers") == []


def test_the_lora_that_changes_less_is_the_one_to_lower(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1))
    report = run([entry(a, 1.0), entry(b, 1.8)])
    (suggestion,) = of_kind(report, "lower_strength")
    assert (suggestion.lora, suggestion.other) == (0, 1)
    assert suggestion.strength is not None
    assert 0.85 <= suggestion.strength <= 0.9
    assert "a.safetensors (LoRA 1)" in suggestion.text
    again = only_pair(run([entry(a, suggestion.strength), entry(b, 1.8)]))
    assert again.total.strength_ratio is not None and again.total.strength_ratio < 1.5
    assert 1.0 - suggestion.strength < 0.2  # lowering B would need a change of more than 70%


def test_the_symmetric_case_lowers_the_second_lora(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(1))
    (suggestion,) = of_kind(run([entry(a, 1.8), entry(b, 1.0)]), "lower_strength")
    assert (suggestion.lora, suggestion.other) == (1, 0)
    assert suggestion.strength is not None
    assert 0.85 <= suggestion.strength <= 0.9
    assert "b.safetensors (LoRA 2)" in suggestion.text
    again = only_pair(run([entry(a, 1.8), entry(b, suggestion.strength)]))
    assert again.total.strength_ratio is not None and again.total.strength_ratio < 1.5


def test_the_largest_scale_below_one_is_found_where_the_ratio_is_not_monotonic() -> None:
    # B twice as strong as A, parallel: scaling B only helps below 1/4, scaling A helps just
    # under 1
    assert safe_scale(1.0, 2.0, 2.0, 1.5) == pytest.approx(0.25, abs=1e-3)
    assert safe_scale(2.0, 1.0, 2.0, 1.5) == pytest.approx(1.0, abs=2e-3)
    assert safe_scale(2.0, 1.0, 2.0, 1.5) < 1.0


def test_a_pair_too_strong_only_in_some_blocks_is_fixed_for_its_worst_block(tmp_path: Path) -> None:
    fn_a, fn_b = collide_in(range(16, 18))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run_paths(a, b)
    assert only_pair(report).total.strength_ratio < 1.5  # type: ignore[operator]
    (suggestion,) = of_kind(report, "lower_strength")
    assert suggestion.strength is not None and suggestion.strength < 0.5
    entries = [entry(a), entry(b)]
    entries[suggestion.lora] = entry([a, b][suggestion.lora], suggestion.strength)
    pair = only_pair(run(entries))
    assert all(row.strength_light in (None, Light.GREEN) for row in pair.blocks)
    assert not [r for r in pair.reasons if r.measure == "strength"]


def correlated_fn(own_row: int, shared: float = 0.08) -> FactorFn:
    """A rank-2 update: a shared part (cosine `shared` between any two) and an own part."""
    return pattern_fn([0, own_row], [0, own_row], (shared**0.5, (1 - shared) ** 0.5))


def correlated_three(tmp_path: Path) -> list[Path]:
    return [
        factors_lora(tmp_path, f"{name}.safetensors", correlated_fn(row))
        for name, row in (("a", 1), ("b", 2), ("c", 3))
    ]


def test_three_loras_too_strong_together_get_a_strength_that_fixes_the_sum(tmp_path: Path) -> None:
    paths = correlated_three(tmp_path)
    report = run_paths(*paths)
    assert report.combined.light is Light.YELLOW
    assert all(pair.light is Light.GREEN for pair in report.pairs)
    (suggestion,) = report.suggestions
    assert (suggestion.kind, suggestion.other) == ("lower_strength", -1)
    assert suggestion.strength is not None and 0.0 < suggestion.strength < 1.0
    assert f"{report.loras[suggestion.lora].name} (LoRA {suggestion.lora + 1})" in suggestion.text
    entries = [entry(p) for p in paths]
    entries[suggestion.lora] = entry(paths[suggestion.lora], suggestion.strength)
    again = run(entries)
    assert again.combined.light is Light.GREEN
    assert again.light is Light.GREEN


def test_when_lowering_one_lora_is_not_enough_the_suggestion_says_so(tmp_path: Path) -> None:
    same = [factors_lora(tmp_path, f"{n}.safetensors", pattern_fn([0, 1], [0, 1])) for n in "abc"]
    report = run_paths(*same)
    together = [s for s in report.suggestions if s.other == -1]
    assert len(together) == 1
    assert together[0].strength is None
    assert "lowering this LoRA alone is not enough" in together[0].text
    assert "to 0" not in together[0].text


def test_a_collision_that_holds_most_of_b_suggests_lowering_it_instead_of_limiting_blocks(
    tmp_path: Path,
) -> None:
    fn_a, fn_b = collide_in(range(0, 20))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run([entry(a), entry(b, 0.3)])
    assert of_kind(report, "limit_blocks") == []
    (suggestion,) = of_kind(report, "lower_strength")
    assert suggestion.strength is None
    assert suggestion.reliability is Reliability.TO_VERIFY
    assert (suggestion.lora, suggestion.other) == (1, 0)
    assert "limiting it to the other blocks would leave only" in suggestion.text


@pytest.mark.parametrize(("blocks", "limits"), [(16, True), (17, False)])
def test_limit_blocks_needs_b_to_keep_forty_percent_outside_the_collision(
    tmp_path: Path, blocks: int, limits: bool
) -> None:
    fn_a, fn_b = collide_in(range(0, blocks))
    a = factors_lora(tmp_path, "a.safetensors", fn_a)
    b = factors_lora(tmp_path, "b.safetensors", fn_b)
    report = run([entry(a), entry(b, 0.3)])
    assert bool(of_kind(report, "limit_blocks")) is limits


def test_a_strength_that_rounds_to_zero_is_not_offered_as_a_fix(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", pattern_fn([0, 1], [0, 1]))
    b = factors_lora(tmp_path, "b.safetensors", pattern_fn([0, 1], [0, 1]))
    report = run([entry(a, 0.004), entry(b, 0.004)])
    (suggestion,) = of_kind(report, "lower_strength")
    assert suggestion.strength is None
    assert "lowering this LoRA alone is not enough" in suggestion.text
