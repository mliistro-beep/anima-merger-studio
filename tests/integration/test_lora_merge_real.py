"""Merging two real LoRAs: the output re-reads, and it does what the two LoRAs do together.

Files are found through ANIMA_MERGER_TEST_MODELS. The expectations are computed with the delta
of a module (`core.lora_delta`) and, for the bake, by running the plans of two bakes side by side
tensor by tensor (nothing large is written): baking the merged LoRA into the checkpoint in fp32
must give what baking the two LoRAs separately gives. Run it under a memory cap.
"""

from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest
import torch

from anima_merger.core.arch import GENERATIONS, build_profile, detect_anima
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.lora_apply_plan import build_bake_plan
from anima_merger.core.lora_apply_prepare import prepare
from anima_merger.core.lora_apply_request import BakeRequest, LoraEntry
from anima_merger.core.lora_apply_tensors import BakeRun, baked_tensors
from anima_merger.core.lora_delta import module_delta_for, read_factors
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_format import parse_lora
from anima_merger.core.lora_merge import merge_loras
from anima_merger.core.lora_merge_request import LoraMergeRequest, MergeEntry
from anima_merger.core.precision import Precision
from anima_merger.core.weights import BlockWeights
from tests.real_files import checkpoint_prefix, count_blocks, lora_spec, real_headers
from tests.synthetic import PREFIX_BASE

pytestmark = pytest.mark.integration

PROFILE = build_profile(GENERATIONS[28])
STRENGTHS = (0.8, 0.5)
TORCH_TYPES = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}


def two_loras(dirs: tuple[Path, ...]) -> list[SafetensorsHeader]:
    """The two smallest plain kohya LoRAs of 28 blocks without a text encoder part."""
    found = []
    for header in real_headers(dirs):
        spec = lora_spec(header)
        if (
            spec is not None
            and spec.fmt == "kohya"
            and not spec.text_encoder
            and spec.highest_block == 27
            and "turbo" not in header.path.name.lower()
        ):
            found.append(header)
    if len(found) < 2:
        pytest.skip("need two plain 28-block kohya LoRAs")
    return sorted(found, key=lambda h: h.file_size)[:2]


def checkpoint(dirs: tuple[Path, ...]) -> SafetensorsHeader:
    for header in real_headers(dirs):
        if checkpoint_prefix(header) == PREFIX_BASE and count_blocks(header, PREFIX_BASE) == 28:
            return header
    pytest.skip("need a 28-block checkpoint with the net. prefix")


def merged_real(
    dirs: tuple[Path, ...], tmp_path: Path, **options: Any
) -> tuple[Path, list[SafetensorsHeader]]:
    headers = two_loras(dirs)
    entries = [MergeEntry(h, s) for h, s in zip(headers, STRENGTHS, strict=True)]
    request = LoraMergeRequest(tuple(entries), precision=Precision.FP32, **options)
    out = tmp_path / "merged.safetensors"
    result = merge_loras(request, out, protected=[])
    assert result.stats.modules > 0
    return out, headers


def delta_of(source: LoraSource, reader: TensorReader, name: str, strength: float) -> torch.Tensor:
    """The update of the module `name` of a LoRA, zeros of nothing when it has no such module."""
    module = next(m for m in source.parsed.modules if m.target.module == name)
    down, up = read_factors(reader, source, module)
    return module_delta_for(module, down, up, strength)


@pytest.mark.parametrize("options", [{}, {"mode": "svd", "rank": 128}])
def test_the_merged_update_is_the_sum_of_the_updates(
    real_models_dirs: tuple[Path, ...], tmp_path: Path, options: dict[str, Any]
) -> None:
    out, headers = merged_real(real_models_dirs, tmp_path, **options)
    out_header = read_header(out)
    merged = LoraSource.of(
        out_header, parse_lora(out_header, PROFILE), 1.0, BlockWeights(PROFILE), mapped_blocks=28
    )
    sources = [
        LoraSource.of(h, parse_lora(h, PROFILE), s, BlockWeights(PROFILE), mapped_blocks=28)
        for h, s in zip(headers, STRENGTHS, strict=True)
    ]
    names = {m.target.module for source in sources for m in source.parsed.modules}
    assert {m.target.module for m in merged.parsed.modules} == names
    worst = 0.0
    with open_tensors(out_header) as merged_reader, ExitStack() as stack:
        readers = [stack.enter_context(open_tensors(h)) for h in headers]
        for name in sorted(names):
            want = None
            for source, reader, strength in zip(sources, readers, STRENGTHS, strict=True):
                if any(m.target.module == name for m in source.parsed.modules):
                    part = delta_of(source, reader, name, strength)
                    want = part if want is None else want + part
            assert want is not None
            got = delta_of(merged, merged_reader, name, 1.0)
            worst = max(
                worst, float((got - want).abs().max()) / max(float(want.abs().max()), 1e-12)
            )
    # concat is exact up to float32 rounding; svd at rank 128 may drop the smallest values
    assert worst < (1e-4 if not options else 5e-2)


def test_baking_the_merged_lora_equals_baking_the_two_loras(
    real_models_dirs: tuple[Path, ...], tmp_path: Path
) -> None:
    out, headers = merged_real(real_models_dirs, tmp_path)
    ckpt = checkpoint(real_models_dirs)
    weights = BlockWeights(detect_anima(ckpt).profile)
    separate = BakeRequest(
        ckpt,
        tuple(LoraEntry(h, s, weights) for h, s in zip(headers, STRENGTHS, strict=True)),
        precision=Precision.FP32,
        hash_sources=False,
    )
    together = BakeRequest(
        ckpt, (LoraEntry(read_header(out), 1.0, weights),), precision=Precision.FP32
    )
    plan_a = build_bake_plan(separate, prepare(separate))
    plan_b = build_bake_plan(together, prepare(together))
    assert [s.out_name for s in plan_a.steps] == [s.out_name for s in plan_b.steps]
    changed = 0
    for step, (name_a, data_a), (name_b, data_b) in zip(
        plan_a.steps,
        baked_tensors(plan_a, BakeRun()),
        baked_tensors(plan_b, BakeRun()),
        strict=True,
    ):
        assert name_a == name_b == step.out_name
        dtype = TORCH_TYPES[step.out_dtype]
        a = torch.frombuffer(bytearray(data_a), dtype=dtype).float()
        b = torch.frombuffer(bytearray(data_b), dtype=dtype).float()
        scale = max(float(a.abs().max()), 1e-12)
        assert float((a - b).abs().max()) <= 1e-4 * scale, step.out_name
        changed += step.changed
    assert changed > 0
