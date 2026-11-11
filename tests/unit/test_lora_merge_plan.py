"""The plan of a LoRA merge: modules, ranks, sizes and the options that change them."""

import dataclasses
from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.lora_merge_errors import (
    FormatCannotHoldTextEncoder,
    LoraNotMergeable,
    LoraSizesDiffer,
    NothingToMerge,
    RankTooLarge,
    UnsupportedStoredType,
)
from anima_merger.core.lora_merge_plan import MergePlan, build_merge_plan
from anima_merger.core.lora_merge_prepare import prepare_merge
from anima_merger.core.lora_merge_request import MergeEntry
from anima_merger.core.precision import Precision
from anima_merger.core.weights import BlockWeights
from tests.synthetic import ANIMA_2_9B, TINY_DIMS, write_checkpoint, write_lora
from tests.unit.lora_merge_helpers import entry, make_lora, request_for


def plan_of(entries: list[MergeEntry], **options: object) -> MergePlan:
    request = request_for(entries, **options)
    return build_merge_plan(request, prepare_merge(request))


def test_concat_adds_up_the_ranks_of_every_module(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2)
    b = make_lora(tmp_path, "b.safetensors", rank=3, seed=2)
    plan = plan_of([entry(a), entry(b)])
    assert {m.rank for m in plan.modules} == {5}
    assert len(plan.modules) == 28 * 10
    assert all(len(m.contributions) == 2 for m in plan.modules)
    assert not any(m.truncated for m in plan.modules)


def test_a_module_in_one_lora_only_keeps_its_rank(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2)
    b = make_lora(tmp_path, "b.safetensors", rank=3, modules="with_adaln", seed=2)
    plan = plan_of([entry(a), entry(b)])
    by_rank = {m.target.component: m.rank for m in plan.modules}
    assert by_rank["adaln"] == 3
    assert by_rank["mlp"] == 5


def test_svd_caps_the_rank_by_the_request_the_sum_and_the_sizes(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2)
    b = make_lora(tmp_path, "b.safetensors", rank=3, seed=2)
    low = plan_of([entry(a), entry(b)], mode="svd", rank=4)
    assert {m.rank for m in low.modules} == {4}
    assert all(m.truncated for m in low.modules)
    high = plan_of([entry(a), entry(b)], mode="svd", rank=50)
    assert {m.rank for m in high.modules} == {5}
    assert not any(m.truncated for m in high.modules)


def test_a_zero_weight_contribution_is_dropped_and_counted(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2)
    plan = plan_of([entry(a), entry(b, 0.0)])
    assert plan.skipped_weight_zero == 28 * 10
    assert all(len(m.contributions) == 1 for m in plan.modules)


def test_block_weights_drop_the_modules_of_a_block(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    weights = BlockWeights(build_profile(GENERATIONS[28])).with_block(3, 0.0)
    plan = plan_of([entry(a, 1.0, weights)])
    assert plan.skipped_weight_zero == 10
    assert not any(m.target.block == 3 for m in plan.modules)
    assert len(plan.modules) == 27 * 10


def test_an_alpha_of_zero_makes_no_contribution(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", alpha=0.0, seed=2)
    plan = plan_of([entry(a), entry(b)])
    assert plan.skipped_weight_zero == 28 * 10
    assert {m.rank for m in plan.modules} == {2}


def test_copy_weights_are_counted_apart(tmp_path: Path) -> None:
    from tests.unit.lora_delta_helpers import CopyingWeights

    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2)
    copying = CopyingWeights(build_profile(GENERATIONS[28]))
    plan = plan_of([entry(a), entry(b, 1.0, copying)])
    assert plan.skipped_copy_weights == 28 * 10
    assert {m.rank for m in plan.modules} == {2}


def test_nothing_left_to_write_is_an_error_with_advice(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    with pytest.raises(NothingToMerge, match="strength"):
        plan_of([entry(a, 0.0)])


def test_the_text_encoder_part_follows_the_strength_and_the_option(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", text_encoder=True)
    b = make_lora(tmp_path, "b.safetensors", text_encoder=True, seed=2)
    with_te = plan_of([entry(a), entry(b, 0.5)])
    assert with_te.text_encoder_modules == 196
    assert with_te.modules[-1].is_text_encoder and not with_te.modules[0].is_text_encoder
    assert [m.contributions[1].weight for m in with_te.modules[-3:]] == [0.5, 0.5, 0.5]
    without = plan_of([entry(a), entry(b)], include_text_encoder=False)
    assert without.text_encoder_modules == 0
    assert without.text_encoder_left_out == 2 * 196


def test_the_text_encoder_ignores_the_block_weights(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", text_encoder=True)
    weights = BlockWeights(build_profile(GENERATIONS[28]), global_weight=0.25)
    plan = plan_of([entry(a, 2.0, weights)])
    assert {m.contributions[0].weight for m in plan.modules if m.is_text_encoder} == {2.0}
    assert {m.contributions[0].weight for m in plan.modules if not m.is_text_encoder} == {0.5}


def test_peft_cannot_hold_a_text_encoder_part(tmp_path: Path) -> None:
    a = make_lora(tmp_path, text_encoder=True)
    with pytest.raises(FormatCannotHoldTextEncoder, match="include_text_encoder"):
        plan_of([entry(a)], file_format="peft")
    assert plan_of([entry(a)], file_format="peft", include_text_encoder=False).modules


def test_sizes_that_differ_between_loras_are_refused(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    other = dataclasses.replace(TINY_DIMS, hidden=TINY_DIMS.hidden + 4)
    path = write_lora(tmp_path / "wide.safetensors", blocks=28, dims=other, values="random")
    with pytest.raises(LoraSizesDiffer, match="different sizes"):
        plan_of([entry(a), entry(path)])


def test_a_rank_above_the_limit_is_refused_in_concat(tmp_path: Path) -> None:
    a = make_lora(tmp_path, "a.safetensors", rank=2100)
    b = make_lora(tmp_path, "b.safetensors", rank=2100, seed=2)
    with pytest.raises(RankTooLarge, match="svd"):
        plan_of([entry(a), entry(b)])
    # 5 is the size of the text side of cross-attention k and v, which caps their rank
    ranks = {m.rank for m in plan_of([entry(a), entry(b)], mode="svd", rank=8).modules}
    assert ranks == {5, 8}


def test_the_target_is_the_largest_generation_and_smaller_loras_are_remapped(
    tmp_path: Path,
) -> None:
    small = make_lora(tmp_path, "small.safetensors", blocks=28)
    big = make_lora(tmp_path, "big.safetensors", blocks=ANIMA_2_9B, seed=2)
    request = request_for([entry(small), entry(big)])
    prepared = prepare_merge(request)
    assert prepared.target_blocks == ANIMA_2_9B
    assert [item.remapped for item in prepared.loras] == [True, False]
    plan = build_merge_plan(request, prepared)
    assert len(plan.modules) == ANIMA_2_9B * 10
    assert sum(len(m.contributions) == 2 for m in plan.modules) == 28 * 10


def test_block_weights_for_another_generation_are_refused(tmp_path: Path) -> None:
    from anima_merger.core.weights_errors import BlockCountMismatch

    small = make_lora(tmp_path, "small.safetensors", blocks=28)
    big = make_lora(tmp_path, "big.safetensors", blocks=ANIMA_2_9B, seed=2)
    weights = BlockWeights(build_profile(GENERATIONS[28]))
    with pytest.raises(BlockCountMismatch):
        prepare_merge(request_for([entry(small, 1.0, weights), entry(big)]))


def test_the_output_precision_is_asked_for_or_the_one_of_the_first_lora(tmp_path: Path) -> None:
    bf16 = make_lora(tmp_path, "a.safetensors", dtype="BF16")
    f32 = make_lora(tmp_path, "b.safetensors", seed=2)
    assert plan_of([entry(bf16), entry(f32)]).precision is Precision.BF16
    assert plan_of([entry(f32), entry(bf16)]).precision is Precision.FP32
    assert plan_of([entry(bf16)], precision=Precision.FP16).precision is Precision.FP16


def test_a_stored_type_the_merge_cannot_write_back_is_refused(tmp_path: Path) -> None:
    a = make_lora(tmp_path)
    request = request_for([entry(a)])
    prepared = prepare_merge(request)
    header = prepared.loras[0].entry.header
    module = prepared.loras[0].source.parsed.modules[0]
    tensors = dict(header.tensors)
    tensors[module.up_key] = dataclasses.replace(tensors[module.up_key], dtype="F64")
    odd = dataclasses.replace(header, tensors=tensors)
    changed = dataclasses.replace(
        prepared.loras[0], entry=dataclasses.replace(prepared.loras[0].entry, header=odd)
    )
    with pytest.raises(UnsupportedStoredType, match="Choose an output precision"):
        build_merge_plan(request, dataclasses.replace(prepared, loras=(changed,)))


def test_a_checkpoint_is_not_a_lora(tmp_path: Path) -> None:
    ckpt = write_checkpoint(tmp_path / "c.safetensors", blocks=28)
    with pytest.raises(LoraNotMergeable):
        prepare_merge(request_for([entry(ckpt)]))


def test_the_planned_tensors_of_each_format(tmp_path: Path) -> None:
    a = make_lora(tmp_path, rank=2)
    kohya = plan_of([entry(a)])
    first = kohya.modules[0]
    names = [t.name for t in kohya.planned[:3]]
    base = first.target.kohya_name
    assert names == [f"{base}.alpha", f"{base}.lora_down.weight", f"{base}.lora_up.weight"]
    assert kohya.planned[0].dtype == "F32" and kohya.planned[0].shape == ()
    assert kohya.planned[1].shape == (2, first.in_features)
    assert kohya.planned[2].shape == (first.out_features, 2)
    peft = plan_of([entry(a)], file_format="peft")
    assert [t.name for t in peft.planned[:2]] == [
        f"diffusion_model.{first.target.module}.lora_A.weight",
        f"diffusion_model.{first.target.module}.lora_B.weight",
    ]
    assert len(peft.planned) == 2 * len(peft.modules)
    assert kohya.data_bytes == sum(
        4 * (1 if t.shape == () else t.shape[0] * t.shape[1]) for t in kohya.planned
    )
    assert kohya.paths == (a,)


def test_the_energy_pass_runs_without_callbacks(tmp_path: Path) -> None:
    from anima_merger.core.lora_merge_tensors import factor_bytes, measure_energy

    a = make_lora(tmp_path, "a.safetensors", rank=3)
    b = make_lora(tmp_path, "b.safetensors", rank=3, seed=2)
    plan = plan_of([entry(a), entry(b)], mode="svd", rank=2)
    energies = measure_energy(plan)
    assert len(energies) == len(plan.modules)
    assert all(0.0 < item.share < 1.0 for item in energies)
    seen: list[int] = []
    measure_energy(plan, on_bytes=seen.append)
    assert seen[-1] == factor_bytes(plan) and seen == sorted(seen)
