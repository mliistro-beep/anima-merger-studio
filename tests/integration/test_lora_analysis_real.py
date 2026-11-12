"""Analysis of real LoRAs (read only): the numbers must agree with the block map and the files.

Files come from ANIMA_MERGER_TEST_MODELS (a test is skipped when its file is not there). The
three LoRAs are chosen by name because each has one thing to show: a character LoRA with a
trigger word, the PEFT Turbo LoRA with llm_adapter modules, and a style LoRA with a text encoder
part. Run it under a memory cap.
"""

import math
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from anima_merger.core.arch import build_profile, lora_generation
from anima_merger.core.blockmap import lora_block_map
from anima_merger.core.io import SafetensorsHeader
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_errors import LoraNotAnalyzable
from anima_merger.core.lora_analysis_types import LoraAnalysis
from anima_merger.core.lora_format import IdentifiedLora, identify_lora, parse_lora
from anima_merger.core.safety_types import Code
from tests.real_files import real_headers

pytestmark = pytest.mark.integration

ACL = "acl_angelicacolombi_anima_test1.safetensors"
TURBO = "anima-turbo-lora-v0.2.safetensors"
FANTASTYLE = "80FantaStyleAnimaV2LYCO.safetensors"
REL = 1e-6


def header_named(dirs: tuple[Path, ...], name: str) -> SafetensorsHeader:
    found = [h for h in real_headers(dirs) if h.path.name == name]
    if not found:
        pytest.skip(f"the real file {name} is not in the test folders")
    return found[0]


def timed(header: SafetensorsHeader, record: Callable[[str, object], None]) -> LoraAnalysis:
    start = time.perf_counter()
    analysis = analyze_lora(header)
    record("seconds", round(time.perf_counter() - start, 2))
    return analysis


def check_totals(analysis: LoraAnalysis) -> None:
    weights = analysis.weights
    assert weights is not None
    assert all(r.norm is not None and math.isfinite(r.norm) for r in analysis.modules)
    assert all(r.problem is None for r in analysis.modules)
    assert math.fsum(c.share for c in weights.cells) == pytest.approx(1.0, abs=1e-9)
    assert weights.dit_norm == pytest.approx(
        math.sqrt(math.fsum(c.energy for c in weights.cells)), rel=REL
    )
    for row in analysis.modules:
        assert row.effective_rank_90 is not None and row.effective_rank_95 is not None
        assert 0 <= row.effective_rank_90 <= row.effective_rank_95 <= row.rank


def test_the_character_lora_has_its_trigger_and_cells_equal_the_block_map(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    header = header_named(real_models_dirs, ACL)
    analysis = timed(header, record_property)
    assert analysis.file_format == "kohya" and analysis.is_plain
    assert len(analysis.modules) == 280
    assert analysis.ranks is not None
    assert (analysis.ranks.minimum, analysis.ranks.maximum) == (32, 32)
    assert analysis.generation is not None and analysis.generation.blocks == 28
    assert analysis.generation.flagged  # the file does not say its generation
    assert analysis.network is not None
    assert analysis.network.dim_matches is True and analysis.network.alpha_matches is True
    assert analysis.turbo is None
    check_totals(analysis)

    block_map = lora_block_map(header, parse_lora(header, build_profile(lora_generation())))
    assert analysis.weights is not None
    cells = {(c.block, c.component, c.target_group): c for c in analysis.weights.cells}
    assert len(cells) == len(block_map.cells)
    for key, cell in block_map.cells.items():
        mine = cells[(key.block, key.component, key.group)]
        assert mine.energy == pytest.approx(cell.energy, rel=REL)
        assert mine.modules == cell.modules
    assert analysis.weights.dit_energy == pytest.approx(block_map.dit_energy, rel=REL)

    triggers = {c.tag: c for c in analysis.tags.candidates}
    assert triggers["acl"].kind == "likely_trigger"
    assert triggers["acl"].matched_in == "output name"
    assert analysis.tags.state == "ok" and analysis.tags.folders[0].images_estimated is False
    times = analysis.training.times
    assert times.started is not None and times.started.readable
    assert times.duration_seconds is not None and times.duration_seconds > 0
    record_property("negligible_modules", analysis.weights.negligible.total)


def test_the_turbo_lora_has_the_sign_and_llm_adapter_modules(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    analysis = timed(header_named(real_models_dirs, TURBO), record_property)
    assert analysis.file_format == "peft"
    assert analysis.turbo is not None and analysis.turbo.source == "file name"
    codes = {f.code for f in analysis.findings}
    assert Code.TURBO_LORA in codes and Code.LORA_UNVERIFIED_MODULES in codes
    adapter = [g for g in analysis.groups if g.group == "llm_adapter"]
    assert adapter and adapter[0].modules > 0
    assert analysis.weights is not None
    assert any(c.target_group == "llm_adapter" for c in analysis.weights.cells)
    assert all(r.alpha_source == "rank" and r.scale == 1.0 for r in analysis.modules)
    check_totals(analysis)
    adaln = math.fsum(c.energy for c in analysis.weights.cells if c.component == "adaln")
    record_property("adaln_energy_share", round(adaln / analysis.weights.dit_energy, 4))


def test_the_style_lora_has_a_text_encoder_part_apart_from_the_dit(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    analysis = timed(header_named(real_models_dirs, FANTASTYLE), record_property)
    weights = analysis.weights
    assert weights is not None
    assert weights.text_encoder.modules == 196 and weights.text_encoder.norm > 0
    assert weights.dit_modules == 280
    assert not any(c.target_group == "text_encoder" for c in weights.cells)
    assert [g.group for g in analysis.groups][-1] == "text_encoder"
    settings = {s.key: s.value for s in analysis.training.training}
    assert settings["ss_text_encoder_lr"] == "[1, 1]"
    assert analysis.training.dataset.resolution == "1024x1024"
    triggers = {c.tag: c for c in analysis.tags.candidates}
    assert triggers["fantastyle"].kind == "likely_trigger"
    check_totals(analysis)
    record_property("text_encoder_norm", round(weights.text_encoder.norm, 4))


def test_every_real_file_is_analyzed_or_refused_with_a_typed_error(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    analyzed = refused = 0
    for header in real_headers(real_models_dirs):
        verdict = identify_lora(header)
        try:
            analysis = analyze_lora(header, read_weights=False)
        except LoraNotAnalyzable:
            assert not isinstance(verdict, IdentifiedLora), header.path
            refused += 1
        else:
            analyzed += 1
            assert analysis.file_name == header.path.name
            assert analysis.weights is None
    assert analyzed > 0
    record_property("analyzed", analyzed)
    record_property("refused", refused)
