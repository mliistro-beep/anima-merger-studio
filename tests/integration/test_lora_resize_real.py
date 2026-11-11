"""Resizing a real rank-32 LoRA: at full rank it gives the source back, at 16 it reports the loss.

Files are found through ANIMA_MERGER_TEST_MODELS (skipped when there is none). The expected
updates are computed with the delta of a module (`core.lora_delta`) on the source and on the
output, a few modules at a time. Run it under a memory cap.
"""

from contextlib import ExitStack
from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.io_tensor_data import TensorReader, open_tensors
from anima_merger.core.lora_delta import module_delta_for, read_factors
from anima_merger.core.lora_delta_source import LoraSource
from anima_merger.core.lora_format import parse_lora
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.lora_resize import LoraResizeRequest, check_lora_resize, resize_lora
from anima_merger.core.precision import Precision
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from anima_merger.core.weights import BlockWeights
from tests.real_files import lora_spec, real_headers

pytestmark = pytest.mark.integration

PROFILE = build_profile(GENERATIONS[28])
SOURCE_RANK = 32
SAMPLE = 6  # modules compared one by one


def rank_32_lora(dirs: tuple[Path, ...]) -> SafetensorsHeader:
    """The smallest plain kohya LoRA of 28 blocks, rank 32, without a text encoder part."""
    found = []
    for header in real_headers(dirs):
        spec = lora_spec(header)
        if (
            spec is not None
            and spec.fmt == "kohya"
            and spec.rank == SOURCE_RANK
            and not spec.text_encoder
            and spec.highest_block == 27
        ):
            found.append(header)
    if not found:
        pytest.skip("need a plain 28-block kohya LoRA of rank 32")
    return min(found, key=lambda header: header.file_size)


def source_of(header: SafetensorsHeader) -> LoraSource:
    return LoraSource.of(
        header, parse_lora(header, PROFILE), 1.0, BlockWeights(PROFILE), mapped_blocks=28
    )


def update_of(source: LoraSource, reader: TensorReader, name: str) -> torch.Tensor:
    module = next(m for m in source.parsed.modules if m.target.module == name)
    down, up = read_factors(reader, source, module)
    return module_delta_for(module, down, up, 1.0)


def compared_modules(source: LoraSource) -> list[str]:
    names = sorted(m.target.module for m in source.parsed.modules)
    step = max(1, len(names) // SAMPLE)
    return names[::step][:SAMPLE]


def relative_error(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).abs().max()) / max(float(want.abs().max()), 1e-12)


def test_a_resize_at_full_rank_gives_back_the_source(
    real_models_dirs: tuple[Path, ...], tmp_path: Path
) -> None:
    header = rank_32_lora(real_models_dirs)
    rule = RankRule(RankMethod.FIXED, None, SOURCE_RANK)
    out = tmp_path / "full.safetensors"
    result = resize_lora(
        LoraResizeRequest(header, rule, precision=Precision.FP32), out, protected=[]
    )
    assert result.summary.energy_share == pytest.approx(1.0, abs=1e-9)
    assert all(m.new_rank <= SOURCE_RANK for m in result.modules)
    out_header = read_header(out)
    source, resized = source_of(header), source_of(out_header)
    assert {m.target.module for m in resized.parsed.modules} == {
        m.target.module for m in source.parsed.modules
    }
    with ExitStack() as stack:
        reader = stack.enter_context(open_tensors(header))
        out_reader = stack.enter_context(open_tensors(out_header))
        worst = max(
            relative_error(update_of(resized, out_reader, name), update_of(source, reader, name))
            for name in compared_modules(source)
        )
    assert worst < 1e-4


def test_a_resize_to_rank_16_reports_the_loss_and_the_file_reads_back(
    real_models_dirs: tuple[Path, ...], tmp_path: Path
) -> None:
    header = rank_32_lora(real_models_dirs)
    request = LoraResizeRequest(header, RankRule(RankMethod.FIXED, None, 16))
    check = check_lora_resize(request)
    out = tmp_path / "r16.safetensors"
    result = resize_lora(request, out, protected=[])
    assert {m.new_rank for m in result.modules} == {16}
    assert {m.old_rank for m in result.modules} == {SOURCE_RANK}
    assert result.summary.energy_share is not None and 0.0 < result.summary.energy_share < 1.0
    assert all(0.0 < m.energy_share <= 1.0 for m in result.modules if m.energy_share is not None)
    assert len(result.summary.weakest) == 5
    assert result.summary.size_after == out.stat().st_size < result.summary.size_before
    assert 0 <= check.estimated_bytes - out.stat().st_size <= 16
    assert check.summary.energy_share == pytest.approx(result.summary.energy_share, rel=1e-9)
    recipe = read_any_recipe(read_header(out))
    assert isinstance(recipe, LoraMergeRecipe) and recipe == result.recipe
    assert recipe.operation == "lora_resize" and recipe.rank == 16
    out_header = read_header(out)
    resized = source_of(out_header)
    assert {m.rank for m in resized.parsed.modules} == {16}
