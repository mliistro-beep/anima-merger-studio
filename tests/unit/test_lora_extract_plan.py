"""The plan of a LoRA extraction, made from headers alone: which modules, what rank, what type."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger.core.arch import PREFIXES
from anima_merger.core.io import read_header
from anima_merger.core.lora_extract_errors import (
    ExtractGenerationsDiffer,
    ExtractShapesDiffer,
    NothingToExtract,
    UnsupportedWeightType,
)
from anima_merger.core.lora_extract_plan import (
    ExtractPlan,
    ModuleMeasure,
    build_extract_plan,
    prepare_extract,
)
from anima_merger.core.lora_extract_request import ExtractGroup
from anima_merger.core.precision import Precision
from tests.unit.bake_helpers import retyped
from tests.unit.lora_extract_helpers import (
    WIDE_DIMS,
    fixed,
    make_base,
    module_keys,
    pair,
    request_for,
)


def plan_of(base: Path, tuned: Path, rule_: Any = None, **options: Any) -> ExtractPlan:
    request = request_for(base, tuned, rule_, **options)
    return build_extract_plan(request, prepare_extract(request))


def test_the_default_plan_has_the_ten_attention_and_mlp_modules_of_every_block(
    tmp_path: Path,
) -> None:
    base, tuned = pair(tmp_path)
    plan = plan_of(base, tuned)
    assert len(plan.modules) == 280 and plan.candidates == 280 and plan.identical == 0
    first = plan.modules[0]
    assert first.target.module == "blocks.0.self_attn.q_proj"
    assert (first.base_key, first.tuned_key) == (
        "net.blocks.0.self_attn.q_proj.weight",
        "net.blocks.0.self_attn.q_proj.weight",
    )
    assert plan.modules[9].target.module == "blocks.0.mlp.layer2"
    assert plan.modules[10].target.module == "blocks.1.self_attn.q_proj"
    assert {m.target.component for m in plan.modules} == {"self_attn", "cross_attn", "mlp"}


def test_adaln_and_llm_adapter_are_in_only_on_request(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    adaln = plan_of(base, tuned, include={ExtractGroup.ATTN_MLP, ExtractGroup.ADALN})
    assert len(adaln.modules) == 280 + 168
    assert {m.target.component for m in adaln.modules} >= {"adaln"}
    both = plan_of(
        base, tuned, include={ExtractGroup.ATTN_MLP, ExtractGroup.ADALN, ExtractGroup.LLM_ADAPTER}
    )
    assert len(both.modules) == 280 + 168 + 61
    only = plan_of(base, tuned, include={ExtractGroup.LLM_ADAPTER})
    assert len(only.modules) == 61
    assert all(m.target.group == "llm_adapter" for m in only.modules)
    assert not any("final_layer" in m.target.module for m in both.modules)


def test_the_rank_of_a_module_is_the_rule_capped_by_its_size(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path, modules="with_adaln")
    plan = plan_of(base, tuned, fixed(6), include=set(ExtractGroup))
    by_name = {m.target.module: m for m in plan.modules}
    q = by_name["blocks.0.self_attn.q_proj"]  # 8 x 8
    assert (q.out_features, q.in_features, q.rank, q.cap) == (8, 8, 6, 6)
    k = by_name["blocks.0.cross_attn.k_proj"]  # 8 x 5
    assert (k.out_features, k.in_features, k.rank) == (8, 5, 5)
    ada = by_name["blocks.0.adaln_modulation_mlp.2"]  # 24 x 3
    assert (ada.out_features, ada.in_features, ada.rank) == (24, 3, 3)
    huge = plan_of(base, tuned, fixed(4096))
    assert {m.rank for m in huge.modules} == {8, 5}


def test_the_planned_tensors_follow_the_kohya_names_and_shapes(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    plan = plan_of(base, tuned, fixed(4))
    names = [item.name for item in plan.planned[:6]]
    assert names == [
        "lora_unet_blocks_0_self_attn_q_proj.alpha",
        "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight",
        "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight",
        "lora_unet_blocks_0_self_attn_k_proj.alpha",
        "lora_unet_blocks_0_self_attn_k_proj.lora_down.weight",
        "lora_unet_blocks_0_self_attn_k_proj.lora_up.weight",
    ]
    assert [(i.dtype, i.shape) for i in plan.planned[:3]] == [
        ("F32", ()),
        ("F32", (4, 8)),
        ("F32", (8, 4)),
    ]
    assert plan.data_bytes == sum(
        4 * (1 + m.rank * (m.in_features + m.out_features)) for m in plan.modules
    )


def test_the_peft_names_have_no_alpha(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    plan = plan_of(base, tuned, fixed(4), file_format="peft")
    assert [item.name for item in plan.planned[:2]] == [
        "diffusion_model.blocks.0.self_attn.q_proj.lora_A.weight",
        "diffusion_model.blocks.0.self_attn.q_proj.lora_B.weight",
    ]


def test_the_two_file_prefixes_are_accepted_in_any_combination(tmp_path: Path) -> None:
    for prefix, other in ((PREFIXES[0], PREFIXES[1]), (PREFIXES[1], PREFIXES[0])):
        folder = tmp_path / prefix.strip(".").replace(".", "_")
        folder.mkdir()
        base, tuned = pair(folder, prefix=prefix, tuned_prefix=other)
        plan = plan_of(base, tuned)
        first = plan.modules[0]
        assert first.base_key == prefix + "blocks.0.self_attn.q_proj.weight"
        assert first.tuned_key == other + "blocks.0.self_attn.q_proj.weight"
        assert len(plan.modules) == 280


def test_checkpoints_of_different_generations_are_refused_with_the_advice(tmp_path: Path) -> None:
    small = make_base(tmp_path, "a.safetensors", blocks=28)
    large = make_base(tmp_path, "b.safetensors", blocks=40)
    request = request_for(small, large)
    with pytest.raises(ExtractGenerationsDiffer) as caught:
        prepare_extract(request)
    text = str(caught.value)
    assert "28 blocks" in text and "40 blocks" in text and "b.safetensors" in text
    assert "same generation" in text and "cannot be remapped" in text


def test_checkpoints_with_other_shapes_are_refused_naming_the_sizes(tmp_path: Path) -> None:
    base = make_base(tmp_path, "a.safetensors")
    wide = make_base(tmp_path, "b.safetensors", dims=WIDE_DIMS)
    with pytest.raises(ExtractShapesDiffer) as caught:
        prepare_extract(request_for(base, wide))
    text = str(caught.value)
    assert "hidden width 8 against 64" in text and "same model size" in text
    assert "b.safetensors" in text


def test_a_scaled_fp8_file_is_refused_before_anything_else(tmp_path: Path) -> None:
    from anima_merger.core.io import ScaledFp8File

    base, tuned = pair(tmp_path)
    header = read_header(tuned)
    key = next(iter(header.tensors))
    marked = replace(
        header,
        tensors={**header.tensors, "scaled_fp8": replace(header.tensors[key], name="scaled_fp8")},
    )
    with pytest.raises(ScaledFp8File):
        prepare_extract(replace(request_for(base, tuned), tuned=marked))


def test_the_stored_type_of_the_tuned_weights_is_kept_by_default(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path, dtype="BF16")
    plan = plan_of(base, tuned)
    assert plan.precision is Precision.BF16 and plan.stored_types == ("BF16",)
    assert {item.dtype for item in plan.planned if item.shape} == {"BF16"}
    assert plan.planned[0].dtype == "F32"  # the alpha is always float32


def test_a_precision_overrides_the_stored_type(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path, dtype="BF16")
    plan = plan_of(base, tuned, precision=Precision.FP32)
    assert plan.precision is Precision.FP32 and plan.stored_types == ()


def test_mixed_types_take_the_type_of_the_first_module_and_list_them(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    mixed = retyped(
        tuned, tmp_path / "mixed.safetensors", {"net.blocks.1.mlp.layer1.weight": "F64"}
    )
    plan = plan_of(base, mixed)
    assert plan.precision is Precision.FP32
    assert plan.stored_types == ("F32", "F64")


def test_a_stored_type_that_cannot_be_written_back_is_set_aside_when_others_exist(
    tmp_path: Path,
) -> None:
    base, tuned = pair(tmp_path)
    odd = retyped(
        tuned, tmp_path / "odd.safetensors", {"net.blocks.0.self_attn.q_proj.weight": "F64"}
    )
    plan = plan_of(base, odd)
    assert plan.precision is Precision.FP32 and plan.stored_types == ("F32", "F64")
    assert plan_of(base, odd, precision=Precision.BF16).precision is Precision.BF16


def test_only_unsupported_types_need_a_precision(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    keys = {f"net.{k}": "F64" for k in module_keys()}
    odd = retyped(tuned, tmp_path / "odd.safetensors", keys)
    with pytest.raises(UnsupportedWeightType) as caught:
        plan_of(base, odd)
    assert "F64" in str(caught.value) and "fp32, bf16 or fp16" in str(caught.value)


def test_the_measures_drop_the_identical_modules_and_set_the_ranks(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    plan = plan_of(base, tuned, fixed(4))
    measures = [
        ModuleMeasure(m.target.module, index % 3 == 0, 2 + index % 2, 1.0, 2.0, 3.0)
        for index, m in enumerate(plan.modules)
    ]
    measured = plan.with_measures(measures)
    assert measured.identical == len([m for m in measures if m.identical])
    assert len(measured.modules) == 280 - measured.identical
    kept = [m for m in measures if not m.identical]
    assert [m.rank for m in measured.modules] == [k.rank for k in kept]
    assert [m.target.module for m in measured.modules] == [k.module for k in kept]
    assert measured.data_bytes < plan.data_bytes
    assert plan.identical == 0 and len(plan.modules) == 280  # the plan itself is not changed


def test_nothing_is_left_when_every_module_is_identical(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path, delta=lambda key, shape, index: None)
    plan = plan_of(base, tuned)
    measures = [ModuleMeasure(m.target.module, True, 0, 0.0, 0.0, 1.0) for m in plan.modules]
    with pytest.raises(NothingToExtract) as caught:
        plan.with_measures(measures)
    assert "identical" in str(caught.value) and "same model" in str(caught.value)


def test_a_module_missing_in_the_measures_is_a_bug_not_a_silent_skip(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    plan = plan_of(base, tuned)
    with pytest.raises(ValueError):
        plan.with_measures([])


def test_a_measure_for_another_module_is_a_bug_not_a_silent_mix(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    plan = plan_of(base, tuned)
    measures = [ModuleMeasure(m.target.module, False, 1, 1.0, 1.0, 1.0) for m in plan.modules]
    swapped = [measures[1], measures[0], *measures[2:]]
    with pytest.raises(ValueError, match="was given for"):
        plan.with_measures(swapped)
