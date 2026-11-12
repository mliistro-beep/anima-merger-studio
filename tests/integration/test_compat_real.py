"""Compatibility check on real LoRAs (read only), against the calibration study.

The study (outside the repo, `study_acl_ngl/study.py`) computed, on the 280 DiT modules two LoRAs
of the same subject share, the energy-weighted cosine (sum of the inner products over the root
of the product of the summed energies): 0.083 for acl (69 images) against ngl (349 images), with
the strongest shared blocks in the middle of the model (13-20), and about 0.02 against an
unrelated character. `check_compatibility` uses the same definition, so it must give the same
numbers. Two epochs of one LoRA must be a conflict. Files come from ANIMA_MERGER_TEST_MODELS (a
test is skipped when a file is not there). Run it under a memory cap.
"""

from collections.abc import Callable
from functools import cache
from pathlib import Path

import pytest

from anima_merger.core.compat import check_compatibility
from anima_merger.core.compat_request import CompatRequest
from anima_merger.core.compat_types import CompatReport, Light
from anima_merger.core.lora_merge_request import MergeEntry
from tests.real_files import real_headers

pytestmark = pytest.mark.integration

ACL = "acl_angelicacolombi_anima_test1.safetensors"
NGL = "ngl_angelicacolombi_V2.safetensors"
BLB = "blb_biancalabomb_V2_anima_test1.safetensors"
BLB_EPOCH_4 = "blb_biancalabomb_V2_anima_test1-000004.safetensors"
STUDY_ACL_NGL = 0.083
TOP_BLOCKS = 4  # the strongest shared blocks looked at
MIDDLE_BLOCKS = range(13, 21)


@cache
def pair_report(dirs: tuple[Path, ...], first: str, second: str) -> CompatReport:
    headers = {h.path.name: h for h in real_headers(dirs)}
    for name in (first, second):
        if name not in headers:
            pytest.skip(f"the real file {name} is not in the test folders")
    return check_compatibility(
        CompatRequest((MergeEntry(headers[first]), MergeEntry(headers[second])))
    )


def record_pair(report: CompatReport, record: Callable[[str, object], None]) -> None:
    pair = report.pairs[0]
    total = pair.total
    record("cosine", round(total.cosine or 0.0, 4))
    record("overlap", round(total.overlap or 0.0, 4))
    record("chance", round(total.chance or 0.0, 4))
    record("strength_ratio", round(total.strength_ratio or 0.0, 4))
    record("light", pair.light.value)
    ranked = sorted(pair.blocks, key=lambda row: row.measures.cosine or -1.0, reverse=True)
    record("top_blocks", ",".join(f"{r.block}:{r.measures.cosine:.3f}" for r in ranked[:6]))
    record("modules", total.modules)
    record("prompt_cosine", round(pair.prompt.measures.cosine or 0.0, 4))
    record("prompt_overlap", round(pair.prompt.measures.overlap or 0.0, 4))
    record("kv_share", ",".join(f"{item.kv_share:.4f}" for item in report.loras))
    record("adaln_share", ",".join(f"{item.adaln_share:.4f}" for item in report.loras))
    record("triggers", ";".join("/".join(item.likely_triggers) for item in report.loras))
    record("findings", ",".join(f.code.value for f in report.findings))
    record("suggestions", ",".join(s.kind for s in report.suggestions))


def test_two_loras_of_the_same_subject_have_the_cosine_of_the_study(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    report = pair_report(real_models_dirs, ACL, NGL)
    record_pair(report, record_property)
    pair = report.pairs[0]
    assert pair.total.modules == 280
    assert pair.total.cosine == pytest.approx(STUDY_ACL_NGL, abs=0.005)
    ranked = sorted(pair.blocks, key=lambda row: row.measures.cosine or -1.0, reverse=True)
    assert {row.block for row in ranked[:TOP_BLOCKS]} <= set(MIDDLE_BLOCKS)
    assert pair.light is not Light.RED
    assert pair.total.overlap is not None and pair.total.chance is not None
    assert pair.total.chance < pair.total.overlap < 0.6


def test_two_loras_of_different_subjects_are_nearly_orthogonal(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    report = pair_report(real_models_dirs, ACL, BLB)
    record_pair(report, record_property)
    pair = report.pairs[0]
    assert abs(pair.total.cosine or 1.0) < 0.06
    assert pair.light is not Light.RED


def test_two_epochs_of_the_same_lora_are_a_conflict(
    real_models_dirs: tuple[Path, ...], record_property: Callable[[str, object], None]
) -> None:
    report = pair_report(real_models_dirs, BLB_EPOCH_4, BLB)
    record_pair(report, record_property)
    pair = report.pairs[0]
    assert (pair.total.cosine or 0.0) > 0.5
    assert pair.light is Light.RED
    assert any(r.measure == "cosine" and r.light is Light.RED for r in pair.reasons)
