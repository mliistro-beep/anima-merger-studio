"""The warnings of a finished job carry a code (M4.10b3): each result type keeps `findings`, and
`warnings` is only their messages, so the CLI prints the same text as before.

The codes of the producers are checked here; that every code has a guide card is checked in
`test_guide_checks.py`.
"""

import dataclasses
from pathlib import Path

import pytest

from anima_merger.core.lora_apply_result import BakeResult
from anima_merger.core.lora_apply_rounding import RoundingStats, rounding_findings
from anima_merger.core.lora_extract_result import (
    ExtractCheck,
    ExtractSummary,
    LoraExtractResult,
    identical_findings,
)
from anima_merger.core.lora_format.convert import LoraConversionResult
from anima_merger.core.lora_merge_metadata import MetadataResult, SourceMetadata, build_metadata
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.lora_merge_result import (
    LoraMergeResult,
    MergeEnergy,
    MergeStats,
    energy_findings,
)
from anima_merger.core.lora_merge_tensors import ModuleEnergy
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.lora_resize_result import (
    LoraResizeCheck,
    LoraResizeResult,
    RankSpread,
    ResizeSummary,
    small_modules_findings,
)
from anima_merger.core.merge_request import MergeResult
from anima_merger.core.precision import LossTally, Precision, PrecisionResult, precision_findings
from anima_merger.core.remap_checkpoint import PrefixResult
from anima_merger.core.remap_lora import LoraRemapResult
from anima_merger.core.remap_lora_source import SourceChoice, resolve_source_from_floor
from anima_merger.core.remap_lora_text import reach_finding
from anima_merger.core.remap_stamp import RemapStamp
from anima_merger.core.safety_types import Code, Finding, Level, Reliability, warning

PATH = Path("/models/lora.safetensors")
FIXED_4 = RankRule(RankMethod.FIXED, None, 4)
FIXED_8 = RankRule(RankMethod.FIXED, None, 8)
RESULT_TYPES = (
    BakeResult,
    LoraRemapResult,
    LoraMergeResult,
    PrefixResult,
    MergeResult,
    MetadataResult,
    SourceChoice,
    LoraExtractResult,
    ExtractCheck,
    LoraConversionResult,
    LoraResizeResult,
    LoraResizeCheck,
    PrecisionResult,
)


def codes(findings: tuple[Finding, ...]) -> list[Code]:
    return [finding.code for finding in findings]


@pytest.mark.parametrize("kind", RESULT_TYPES, ids=lambda kind: kind.__name__)
def test_each_result_keeps_findings_and_the_warnings_are_their_messages(kind: type) -> None:
    fields = {field.name: field.type for field in dataclasses.fields(kind)}
    assert fields["findings"] == tuple[Finding, ...]
    assert "warnings" not in fields
    found = (warning(Code.PRECISION_ZEROED, "one"), warning(Code.REMAP_NO_BLOCKS, "two"))
    stand_in = type("StandIn", (), {"findings": found})()
    prop = vars(kind)["warnings"]
    assert isinstance(prop, property) and prop.fget is not None
    assert prop.fget(stand_in) == ("one", "two")


def test_precision_findings_have_a_code_for_each_case() -> None:
    assert codes(precision_findings(Precision.FP8, LossTally())) == [Code.PRECISION_ALREADY_FP8]
    (fp8,) = precision_findings(Precision.FP8, LossTally(nonzero=10, zeroed=1, converted=1))
    assert fp8.code is Code.PRECISION_FP8_LOSS and fp8.reliability is Reliability.TO_VERIFY
    (zeroed,) = precision_findings(Precision.BF16, LossTally(nonzero=10, zeroed=2, converted=1))
    assert zeroed.code is Code.PRECISION_ZEROED and "rounded to zero" in zeroed.message
    assert precision_findings(Precision.BF16, LossTally(nonzero=10, converted=1)) == ()


@pytest.mark.parametrize(("mean", "worst"), [(0.5, 0.6), (0.001, 0.6)])
def test_the_rounding_of_a_bake_is_a_probable_finding(mean: float, worst: float) -> None:
    (found,) = rounding_findings(RoundingStats(3, mean, worst, "w"), Precision.BF16)
    assert found.code is Code.BAKE_ROUNDING_LOSS and found.reliability is Reliability.PROBABLE


def test_a_source_generation_has_a_code_for_where_it_came_from() -> None:
    guessed = RemapStamp(28, 40, assumed=True)
    assert codes(resolve_source_from_floor(PATH, 28, None, None).findings) == [
        Code.REMAP_SOURCE_ASSUMED
    ]
    assert codes(resolve_source_from_floor(PATH, 28, None, guessed).findings) == [
        Code.REMAP_SOURCE_FROM_STAMP,
        Code.REMAP_FIRST_SOURCE_ASSUMED,
    ]
    assert codes(resolve_source_from_floor(PATH, 28, 40, guessed).findings) == [
        Code.REMAP_FIRST_SOURCE_ASSUMED
    ]
    assert codes(resolve_source_from_floor(PATH, 28, 52, guessed).findings) == [
        Code.REMAP_STAMP_DISAGREES
    ]
    assert resolve_source_from_floor(PATH, 28, 40, None).findings == ()
    for finding in resolve_source_from_floor(PATH, 28, None, guessed).findings:
        assert finding.reliability is Reliability.TO_VERIFY


def test_the_reach_of_a_remap_has_a_code() -> None:
    none = reach_finding(None, 40)
    assert none is not None and none.code is Code.REMAP_NO_BLOCKS
    smaller = reach_finding(10, 52)
    assert smaller is not None and smaller.code is Code.REMAP_LOOKS_SMALLER
    assert smaller.reliability is Reliability.TO_VERIFY
    assert reach_finding(45, 52) is None


def test_the_energy_lost_by_a_merge_or_a_resize_is_to_verify() -> None:
    low = ModuleEnergy("m", 4, 0.5, 1.0)
    (found,) = energy_findings(MergeEnergy(0.5, (low,), (low,)), FIXED_4)
    assert found.code is Code.LORA_ENERGY_LOST and found.reliability is Reliability.TO_VERIFY
    assert energy_findings(MergeEnergy(1.0, (), ()), FIXED_4) == ()


def _resize_summary(below_request: int) -> ResizeSummary:
    spread = RankSpread(4, 4.0, 4)
    stats = MergeStats(**{field.name: 0 for field in dataclasses.fields(MergeStats)})
    return ResizeSummary(4, spread, spread, 1, 1, None, (), below_request, stats)


def test_the_small_modules_of_a_resize_have_a_code() -> None:
    (found,) = small_modules_findings(_resize_summary(2), FIXED_8)
    assert found.code is Code.RESIZE_SMALL_MODULES and found.level is Level.WARNING
    assert small_modules_findings(_resize_summary(0), FIXED_8) == ()


def test_the_identical_modules_of_an_extraction_have_a_code() -> None:
    spread = RankSpread(4, 4.0, 4)
    summary = ExtractSummary(10, 3, 7, spread, 1, None, (), (), ())
    assert codes(identical_findings(summary)) == [Code.EXTRACT_IDENTICAL_MODULES]
    assert identical_findings(dataclasses.replace(summary, identical=0)) == ()


def _source(name: str, **metadata: str) -> SourceMetadata:
    return SourceMetadata(Path(f"/models/{name}.safetensors"), metadata)


def test_the_metadata_findings_have_a_code_for_each_cause() -> None:
    def found(*sources: SourceMetadata, mode: MetadataMode = MetadataMode.MERGED) -> list[Code]:
        return codes(build_metadata(mode, sources, "{}", rank=4).findings)

    skipped = found(_source("a", odd="a\x00b"), mode=MetadataMode.FIRST)
    assert skipped == [Code.METADATA_ENTRIES_SKIPPED]
    differ = found(_source("a", ss_network_module="x"), _source("b", ss_network_module="y"))
    assert Code.METADATA_KEYS_LEFT_OUT in differ
    assert found(_source("a", ss_tag_frequency="nope")) == [Code.METADATA_TAGS_UNREADABLE]
