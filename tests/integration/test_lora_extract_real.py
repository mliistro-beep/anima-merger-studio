"""Extracting a rank-4 LoRA from a real pair of checkpoints: base v1.0 and aesthetic v1.1.

Files are found through ANIMA_MERGER_TEST_MODELS (skipped when the two are not there). The output
must read back as a plain Anima LoRA of 28 blocks, with the recipe of the extraction, an energy in
(0, 1] and, for a few modules, the error of the randomized factors must be close to the best
rank-4 matrix (the exact SVD of the difference, computed here). Run it under a memory cap; it
reads each checkpoint twice and takes about a minute and a half.
"""

from pathlib import Path

import pytest
import torch

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.io import SafetensorsHeader, read_header
from anima_merger.core.io_tensor_data import open_tensors
from anima_merger.core.lora_extract import check_lora_extract, extract_lora
from anima_merger.core.lora_extract_request import LoraExtractRequest
from anima_merger.core.lora_extract_result import LoraExtractResult
from anima_merger.core.lora_format import parse_lora
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from tests.real_files import real_headers

pytestmark = pytest.mark.integration

RANK = 4
PROFILE = build_profile(GENERATIONS[28])
SAMPLE = ("blocks.0.self_attn.q_proj", "blocks.5.cross_attn.k_proj")
OPTIMAL_ERROR = 1.02  # the randomized error against the best rank-4 error, at most


def pair_of(dirs: tuple[Path, ...]) -> tuple[SafetensorsHeader, SafetensorsHeader]:
    names = {h.path.name: h for h in real_headers(dirs)}
    base, tuned = (
        names.get("anima_baseV10.safetensors"),
        names.get("anima_aestheticV11.safetensors"),
    )
    if base is None or tuned is None:
        pytest.skip("need anima_baseV10 and anima_aestheticV11")
    return base, tuned


def check_file(
    out: Path, result: LoraExtractResult, base: SafetensorsHeader, tuned: SafetensorsHeader
) -> None:
    header = read_header(out)
    parsed = parse_lora(header, PROFILE)
    assert len(parsed.modules) == 280 and not parsed.text_encoder_modules
    assert {module.rank for module in parsed.modules} == {RANK}
    assert {module.alpha for module in parsed.modules} == {float(RANK)}  # scale 1
    recipe = read_any_recipe(header)
    assert isinstance(recipe, LoraExtractRecipe) and recipe == result.recipe
    assert (recipe.base.file_name, recipe.tuned.file_name) == (base.path.name, tuned.path.name)
    assert (recipe.base.prefix, recipe.tuned.prefix) == ("net.", "model.diffusion_model.")
    assert recipe.energy_kept is None  # a fixed rank: the energy is measured while writing
    assert recipe.svd.method == "randomized"
    assert header.metadata["ss_network_dim"] == str(RANK)
    summary = result.summary
    assert summary.identical == 0 and summary.extracted == 280
    assert summary.energy_share is not None and 0.0 < summary.energy_share <= 1.0
    assert len(summary.blocks) == 28 and all(b.relative_change > 0 for b in summary.blocks)


def check_sample(
    out: Path, result: LoraExtractResult, base: SafetensorsHeader, tuned: SafetensorsHeader
) -> None:
    shares = {m.module: m.energy_share for m in result.modules}
    with open_tensors(base) as a, open_tensors(tuned) as b, open_tensors(read_header(out)) as r:
        for name in SAMPLE:
            delta = (
                b.read(f"model.diffusion_model.{name}.weight") - a.read(f"net.{name}.weight")
            ).double()
            stem = "lora_unet_" + name.replace(".", "_")
            product = (
                r.read(f"{stem}.lora_up.weight").double()
                @ r.read(f"{stem}.lora_down.weight").double()
            )
            singular = torch.linalg.svdvals(delta)
            best_error = float((singular[RANK:] ** 2).sum())
            error = float(((delta - product) ** 2).sum())
            assert error <= OPTIMAL_ERROR * best_error, name
            assert shares[name] == pytest.approx(1.0 - error / float((delta**2).sum()), abs=1e-4)


def test_a_rank_4_extraction_of_a_real_pair_reads_back_and_is_close_to_the_best_matrix(
    real_models_dirs: tuple[Path, ...], tmp_path: Path
) -> None:
    base, tuned = pair_of(real_models_dirs)
    rule = RankRule(RankMethod.FIXED, None, RANK)
    asked = LoraExtractRequest(base, tuned, rule=rule, hash_sources=False)
    estimate = check_lora_extract(asked).estimated_bytes
    out = tmp_path / "lora.safetensors"
    result = extract_lora(asked, out, protected=[])
    assert read_header(out).file_size == estimate  # no module is identical: the estimate is exact
    check_file(out, result, base, tuned)
    check_sample(out, result, base, tuned)
