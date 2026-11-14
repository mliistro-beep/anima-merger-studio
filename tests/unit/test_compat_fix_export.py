"""The JSON document of a conflict fix: the full report plus the recipe, plain JSON types."""

import json
from pathlib import Path
from typing import Any

import pytest

from anima_merger import __version__
from anima_merger.core.compat_fix import check_compat_fix
from anima_merger.core.compat_fix_export import fix_check_document, fix_result_document
from anima_merger.core.compat_fix_types import LoraFixCheck, LoraFixResult
from tests.unit.compat_fix_helpers import first_blocks, fix_request, run_fix, two_loras


@pytest.fixture
def made(tmp_path: Path) -> tuple[LoraFixResult, LoraFixCheck]:
    ref, fix = two_loras(tmp_path, only=first_blocks(3))
    check = check_compat_fix(fix_request(ref, fix, blocks={1}))
    result, _ = run_fix(tmp_path, ref, fix, blocks={1})
    return result, check


def plain(document: dict[str, Any]) -> dict[str, Any]:
    text = json.dumps(document, allow_nan=False, sort_keys=True)
    loaded: dict[str, Any] = json.loads(text)
    return loaded


def test_the_result_document_names_the_file_and_the_size_and_the_recipe(
    made: tuple[LoraFixResult, LoraFixCheck],
) -> None:
    result, _ = made
    document = plain(fix_result_document(result))
    assert document["schema_version"] == 1 and document["kind"] == "compat_fix"
    assert document["app_version"] == __version__ and document["mode"] == "run"
    assert document["file"] == "out.safetensors" and document["size_bytes"] == result.size_bytes
    assert document["recipe"] == json.loads(result.recipe.to_json())
    assert document["recipe"]["schema_version"] == 5


def test_the_check_document_has_no_file_and_the_estimated_size(
    made: tuple[LoraFixResult, LoraFixCheck],
) -> None:
    _, check = made
    document = plain(fix_check_document(check))
    assert document["mode"] == "check" and document["file"] is None
    assert document["size_bytes"] == check.estimated_bytes


def test_the_report_holds_every_number_of_the_report(
    made: tuple[LoraFixResult, LoraFixCheck],
) -> None:
    result, _ = made
    report = plain(fix_result_document(result))["report"]
    source = result.report
    assert report["reference"] == "ref.safetensors" and report["fix"] == "fix.safetensors"
    assert (report["side"], report["amount"], report["directions"]) == ("output", 1.0, "all")
    assert report["blocks"] == [1] and report["precision"] == source.precision
    assert report["target_blocks"] == source.target_blocks
    total = report["total"]
    assert total["before"]["cosine"] == source.total.before.cosine
    assert total["after"]["overlap_adjusted"] == source.total.after.overlap_adjusted
    assert total["remaining"] == source.total.remaining
    assert [b["block"] for b in report["by_block"]] == list(range(source.target_blocks))
    assert [c["component"] for c in report["by_component"]] == [
        c.component for c in source.by_component
    ]
    counts = report["counts"]
    assert counts["corrected"] == source.counts.corrected
    assert counts["total"] == source.counts.total
    assert [f["code"] for f in report["findings"]] == [f.code.value for f in source.findings]
    assert report["reliability_note"] == source.reliability_note
    assert report["low_blocks"] == list(source.low_blocks) and report["problems"] == []
    assert report["changed"] is True and report["input_share"] is None


def test_a_cell_with_no_update_has_a_null_remaining(
    made: tuple[LoraFixResult, LoraFixCheck],
) -> None:
    result, _ = made
    empty = next(b for b in result.report.by_block if b.cell.energy_before == 0.0)
    document = plain(fix_result_document(result))["report"]["by_block"][empty.block]
    assert document["cell"]["remaining"] is None


def test_the_same_inputs_give_the_same_document(
    made: tuple[LoraFixResult, LoraFixCheck],
) -> None:
    result, _ = made
    assert json.dumps(fix_result_document(result)) == json.dumps(fix_result_document(result))


def test_the_problems_are_capped_with_their_real_count(
    made: tuple[LoraFixResult, LoraFixCheck],
) -> None:
    from dataclasses import replace

    from anima_merger.core.compat_export import MAX_JSON_PROBLEMS
    from anima_merger.core.compat_types import ModuleProblem

    result, _ = made
    many = tuple(
        ModuleProblem(1, "fix.safetensors", f"blocks.{n}.mlp.layer1", "has NaN")
        for n in range(MAX_JSON_PROBLEMS + 7)
    )
    capped = replace(result, report=replace(result.report, problems=many))
    report = plain(fix_result_document(capped))["report"]
    assert len(report["problems"]) == MAX_JSON_PROBLEMS
    assert report["problems_total"] == MAX_JSON_PROBLEMS + 7
    assert all(set(p) == {"lora", "name", "module", "problem"} for p in report["problems"])


def test_the_total_of_the_problems_is_zero_when_there_are_none(
    made: tuple[LoraFixResult, LoraFixCheck],
) -> None:
    result, _ = made
    report = plain(fix_result_document(result))["report"]
    assert report["problems"] == [] and report["problems_total"] == 0
