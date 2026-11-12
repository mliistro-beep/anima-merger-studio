"""Facts and findings of the compatibility check: prompt reading, adaLN, triggers, the text
encoder, the remap in memory, repeated files and modules outside the main blocks."""

import json
from pathlib import Path

import pytest
import torch

from anima_merger.core.safety_types import Code, Reliability
from tests.unit.compat_helpers import (
    dense_for,
    factors_lora,
    only_pair,
    oracle,
    random_fn,
    run,
    run_paths,
)
from tests.unit.lora_analysis_helpers import random_factors, write_factors
from tests.unit.lora_merge_helpers import entry
from tests.unit.remap_helpers import remap


def codes(report) -> list[Code]:  # type: ignore[no-untyped-def]
    return [f.code for f in report.findings]


def is_kv(path: str) -> bool:
    return ".cross_attn." in path and path.endswith((".k_proj", ".v_proj"))


def test_the_share_in_cross_attention_k_and_v_is_measured_per_lora(tmp_path: Path) -> None:
    only_kv = factors_lora(tmp_path, "kv.safetensors", random_fn(1), only=lambda m: is_kv(m.path))
    full = factors_lora(tmp_path, "full.safetensors", random_fn(2))
    report = run_paths(only_kv, full)
    dense = dense_for(full, 1.0)
    total = sum(float(v.square().sum()) for v in dense.values())
    kv = sum(float(v.square().sum()) for k, v in dense.items() if is_kv(k))
    assert report.loras[0].kv_share == pytest.approx(1.0)
    assert report.loras[1].kv_share == pytest.approx(kv / total, rel=1e-6)
    assert report.loras[1].kv_energy == pytest.approx(kv, rel=1e-6)


def test_the_prompt_reading_of_a_pair_is_measured_on_k_and_v_only(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(3, rank=3))
    b = factors_lora(tmp_path, "b.safetensors", random_fn(4, rank=2))
    pair = only_pair(run_paths(a, b))
    want = oracle(dense_for(a, 1.0), dense_for(b, 1.0), is_kv)
    assert pair.prompt.measures.modules == 56
    assert pair.prompt.measures.cosine == pytest.approx(want.cosine, abs=1e-6)
    assert pair.prompt.measures.overlap == pytest.approx(want.overlap, abs=1e-5)
    assert pair.prompt.share_a == pytest.approx(run_paths(a, b).loras[0].kv_share, rel=1e-9)


def test_adaln_presence_and_share_are_measured_and_flagged_for_two_loras(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(5), modules="with_adaln")
    b = factors_lora(tmp_path, "b.safetensors", random_fn(6), modules="with_adaln")
    plain = factors_lora(tmp_path, "plain.safetensors", random_fn(7))
    report = run_paths(a, b, plain)
    dense = dense_for(a, 1.0)
    total = sum(float(v.square().sum()) for v in dense.values())
    adaln = sum(float(v.square().sum()) for k, v in dense.items() if "adaln_modulation" in k)
    assert report.loras[0].adaln_modules == 28 * 6
    assert report.loras[0].adaln_share == pytest.approx(adaln / total, rel=1e-6)
    assert report.loras[2].adaln_modules == 0
    assert report.loras[2].adaln_share == 0.0
    (finding,) = [f for f in report.findings if f.code is Code.COMPAT_ADALN_SEVERAL]
    assert finding.reliability is Reliability.TO_VERIFY
    assert "hypothesis" in finding.message
    assert "a.safetensors" in finding.message and "b.safetensors" in finding.message
    assert "plain.safetensors" not in finding.message


def test_adaln_in_a_single_lora_is_not_flagged(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(5), modules="with_adaln")
    plain = factors_lora(tmp_path, "plain.safetensors", random_fn(7))
    assert Code.COMPAT_ADALN_SEVERAL not in codes(run_paths(a, plain))


def tagged(tag: str, count: int = 50) -> dict[str, str]:
    return {
        "ss_tag_frequency": json.dumps({"10_x": {tag: count, "1girl": count}}),
        "ss_dataset_dirs": json.dumps({"10_x": {"n_repeats": 10, "img_count": count}}),
    }


def test_the_same_likely_trigger_in_two_loras_is_a_finding_whatever_the_case(
    tmp_path: Path,
) -> None:
    a = factors_lora(tmp_path, "mychar_a.safetensors", random_fn(1), metadata=tagged("mychar"))
    b = factors_lora(tmp_path, "MyChar_b.safetensors", random_fn(2), metadata=tagged("MyChar"))
    other = factors_lora(tmp_path, "other_c.safetensors", random_fn(3), metadata=tagged("other"))
    report = run_paths(a, b, other)
    assert report.loras[0].likely_triggers == ("mychar",)
    assert report.loras[1].likely_triggers == ("mychar",)
    assert report.loras[2].likely_triggers == ("other",)
    (finding,) = [f for f in report.findings if f.code is Code.COMPAT_SAME_TRIGGER]
    assert "'mychar'" in finding.message
    assert "mychar_a.safetensors" in finding.message and "MyChar_b.safetensors" in finding.message
    assert "other_c" not in finding.message
    assert finding.reliability is Reliability.PROBABLE


def test_different_triggers_or_no_metadata_give_no_trigger_finding(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "mychar_a.safetensors", random_fn(1), metadata=tagged("mychar"))
    b = factors_lora(tmp_path, "other_b.safetensors", random_fn(2), metadata=tagged("other"))
    c = factors_lora(tmp_path, "c.safetensors", random_fn(3))
    report = run_paths(a, b, c)
    assert Code.COMPAT_SAME_TRIGGER not in codes(report)
    assert report.loras[2].likely_triggers == ()


def test_text_encoder_modules_are_measured_on_their_own_line(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1), text_encoder=True)
    b = factors_lora(tmp_path, "b.safetensors", random_fn(2, rank=3), text_encoder=True)
    plain = factors_lora(tmp_path, "plain.safetensors", random_fn(3))
    report = run_paths(a, b, plain)
    pair = report.pairs[0]
    want = oracle(dense_for(a, 1.0), dense_for(b, 1.0), lambda p: p.startswith("layers."))
    assert pair.text_encoder is not None
    assert pair.text_encoder.modules == 196
    assert pair.text_encoder.cosine == pytest.approx(want.cosine, abs=1e-6)
    assert pair.text_encoder.overlap == pytest.approx(want.overlap, abs=1e-5)
    assert pair.text_encoder.strength_ratio == pytest.approx(want.ratio, abs=1e-6)
    dit = oracle(dense_for(a, 1.0), dense_for(b, 1.0), lambda p: p.startswith("blocks."))
    assert pair.total.modules == 280  # the DiT total leaves the text encoder out
    assert pair.total.cosine == pytest.approx(dit.cosine, abs=1e-6)
    assert report.pairs[1].text_encoder is None  # plain has none
    assert report.loras[0].text_encoder_modules == 196
    assert report.loras[2].text_encoder_modules == 0
    assert Code.COMPAT_TEXT_ENCODER in codes(report)


def test_a_smaller_generation_is_remapped_in_memory_like_the_remap_command(
    tmp_path: Path,
) -> None:
    small = factors_lora(tmp_path, "small.safetensors", random_fn(1), blocks=28)
    large = factors_lora(tmp_path, "large.safetensors", random_fn(2), blocks=40)
    _, moved = remap(small, "moved.safetensors", 40)
    in_memory = run_paths(small, large)
    from_file = run_paths(moved, large)
    assert in_memory.target_blocks == 40
    assert len(only_pair(in_memory).blocks) == 40
    a, b = only_pair(in_memory), only_pair(from_file)
    assert a.total.cosine == pytest.approx(b.total.cosine, abs=1e-6)
    assert a.total.overlap == pytest.approx(b.total.overlap, abs=1e-5)
    assert a.total.strength_ratio == pytest.approx(b.total.strength_ratio, abs=1e-6)
    for left, right in zip(a.blocks, b.blocks, strict=True):
        assert left.measures.cosine == pytest.approx(right.measures.cosine, abs=1e-6)
    assert (in_memory.loras[0].made_for_blocks, in_memory.loras[0].remapped) == (28, True)
    assert (in_memory.loras[1].made_for_blocks, in_memory.loras[1].remapped) == (40, False)
    assert Code.LORA_WILL_BE_REMAPPED in codes(in_memory)
    assert a.modules_only_b == 120  # the 12 blocks the manifest inserts have no module of A


def test_block_weights_for_the_target_generation_apply_to_the_remapped_lora(tmp_path: Path) -> None:
    from anima_merger.core.arch import GENERATIONS, build_profile
    from anima_merger.core.weights import BlockWeights

    small = factors_lora(tmp_path, "small.safetensors", random_fn(1), blocks=28)
    large = factors_lora(tmp_path, "large.safetensors", random_fn(2), blocks=40)
    weights = BlockWeights(build_profile(GENERATIONS[40])).with_block(39, 0.0)
    pair = only_pair(run([entry(small), entry(large, 1.0, weights)]))
    assert pair.blocks[39].share_b == 0.0
    assert pair.blocks[39].measures.modules == 0
    assert pair.blocks[38].share_b > 0.0


def test_the_same_file_twice_is_reported_and_adds_up(tmp_path: Path) -> None:
    a = factors_lora(tmp_path, "a.safetensors", random_fn(1))
    report = run_paths(a, a)
    assert Code.SAME_FILE_TWICE in codes(report)
    assert only_pair(report).total.cosine == pytest.approx(1.0, abs=1e-6)


def test_modules_outside_the_main_blocks_count_in_the_total_and_are_flagged(tmp_path: Path) -> None:
    extra = "llm_adapter.blocks.0.self_attn.q_proj"
    paths = []
    for seed, name in ((1, "a.safetensors"), (2, "b.safetensors")):
        modules = {}
        for index, module in enumerate(("blocks.3.self_attn.q_proj", extra)):
            down, up = random_factors(module, 2, seed * 10 + index)
            modules[module] = (down, up, None)
        paths.append(write_factors(tmp_path / name, modules))
    report = run_paths(*paths)
    pair = only_pair(report)
    assert pair.total.modules == 2
    assert [row.component for row in pair.components][-1] == "llm_adapter"
    assert pair.components[-1].measures.modules == 1
    assert Code.LORA_UNVERIFIED_MODULES in codes(report)
    assert all(isinstance(row.block, int) for row in pair.blocks)
    assert torch.isfinite(torch.tensor(pair.total.cosine or 0.0))


@pytest.mark.parametrize("target", [40, 52])
def test_a_remapped_lora_equals_the_dense_update_moved_by_the_manifest(
    tmp_path: Path, target: int
) -> None:
    import re

    from anima_merger.core.arch import manifest_between

    small = factors_lora(tmp_path, "small.safetensors", random_fn(1, rank=3), blocks=28)
    large = factors_lora(tmp_path, "large.safetensors", random_fn(2), blocks=target)
    manifest = manifest_between(28, target)
    moved = {
        re.sub(
            r"^blocks\.(\d+)\.",
            lambda m: f"blocks.{manifest.new_position(int(m.group(1)))}.",
            module,
        ): update
        for module, update in dense_for(small, 0.9).items()
    }
    pair = only_pair(run([entry(small, 0.9), entry(large, 1.0)]))
    want = oracle(moved, dense_for(large, 1.0))
    assert pair.total.cosine == pytest.approx(want.cosine, abs=1e-6)
    assert pair.total.overlap == pytest.approx(want.overlap, abs=1e-5)
    assert pair.total.strength_ratio == pytest.approx(want.ratio, abs=1e-6)
    assert len(pair.blocks) == target
