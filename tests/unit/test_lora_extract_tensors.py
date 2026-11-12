"""The first pass over the weights of a LoRA extraction, and what it does with odd inputs."""

import struct
from pathlib import Path

import pytest
import torch

from anima_merger.core.jobs import Cancelled
from anima_merger.core.lora_delta_errors import InvalidDeltaValue
from anima_merger.core.lora_extract_plan import build_extract_plan, prepare_extract
from anima_merger.core.lora_extract_tensors import measure_modules
from anima_merger.core.lora_rank_rules import RankMethod
from tests.unit.conversion_helpers import reference_tensors
from tests.unit.lora_extract_helpers import (
    extract,
    full_rank,
    make_base,
    pair,
    request_for,
    rule,
    shape_of,
    tuned_copy,
)


def plan_for(base: Path, tuned: Path, rule_=None):  # type: ignore[no-untyped-def]
    request = request_for(base, tuned, rule_)
    return build_extract_plan(request, prepare_extract(request))


def test_the_pass_finds_the_identical_modules_the_ranks_and_the_energies(tmp_path: Path) -> None:
    def delta(key: str, shape: tuple[int, ...], index: int) -> torch.Tensor | None:
        return None if index == 1 else full_rank(shape, seed=index)

    base, tuned = pair(tmp_path, delta=delta)
    plan = plan_for(base, tuned, rule(RankMethod.SV_FRO, 1.0, 3))
    seen: list[int] = []
    measures = measure_modules(plan, on_bytes=seen.append)
    assert len(measures) == 280 and [m.identical for m in measures].count(True) == 1
    assert measures[1].identical and measures[1].module == "blocks.0.self_attn.k_proj"
    first = measures[0]
    a, b = reference_tensors(base), reference_tensors(tuned)
    key = "net.blocks.0.self_attn.q_proj.weight"
    d = (b[key] - a[key]).double()
    s = torch.linalg.svdvals(d)
    assert first.rank == 3
    assert first.total == pytest.approx(float((d**2).sum()), rel=1e-6)
    assert first.kept == pytest.approx(float((s[:3] ** 2).sum()), rel=1e-6)
    assert first.base_energy == pytest.approx(float((a[key].double() ** 2).sum()), rel=1e-6)
    assert 0.0 < first.share < 1.0
    assert seen == sorted(seen) and seen[-1] == plan.read_bytes
    assert len(seen) == 280


def test_the_pass_works_without_a_progress_callback_and_stops_when_asked(tmp_path: Path) -> None:
    base, tuned = pair(tmp_path)
    plan = plan_for(base, tuned, rule(RankMethod.SV_FRO, 0.5, 8))
    assert len(measure_modules(plan)) == 280
    asked = {"n": 0}

    def cancel() -> bool:
        asked["n"] += 1
        return asked["n"] > 3

    with pytest.raises(Cancelled):
        measure_modules(plan, cancel=cancel)
    assert asked["n"] == 4


def test_a_difference_too_large_for_float32_is_refused_with_the_advice(tmp_path: Path) -> None:
    base = make_base(tmp_path)
    key = "blocks.0.self_attn.q_proj.weight"
    count = 8 * 8

    def column(first: float) -> bytes:
        return struct.pack("<f", first) + bytes(4 * (count - 1))

    big = tuned_copy(base, tmp_path / "big.safetensors", {}, raw={key: column(3.0e38)})
    huge = tuned_copy(base, tmp_path / "huge.safetensors", {}, raw={key: column(-3.0e38)})
    assert shape_of(big, key) == (8, 8)
    with pytest.raises(InvalidDeltaValue, match="too large for float32"):
        measure_modules(plan_for(big, huge, rule(RankMethod.SV_FRO, 0.9, 3)))
    with pytest.raises(InvalidDeltaValue, match="blocks.0.self_attn.q_proj"):
        extract(tmp_path, big, huge)
