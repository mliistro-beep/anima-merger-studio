"""The JSON document of a compatibility report: plain types, every field, no folder names."""

import json
import math
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import anima_merger
from anima_merger.core.compat_export import SCHEMA_VERSION, compat_document
from anima_merger.core.compat_types import CompatReport, PairMeasures
from anima_merger.core.io import read_header
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_cli_helpers import collide_in, tagged_metadata
from tests.unit.compat_helpers import factors_lora, random_fn, run, run_paths
from tests.unit.lora_merge_helpers import entry


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("compat_export")


@pytest.fixture(scope="module")
def report(folder: Path) -> CompatReport:
    fn_a, fn_b = collide_in(range(14, 19))
    meta = tagged_metadata("mychar")
    a = factors_lora(folder, "mychar_a.safetensors", fn_a, metadata=meta, text_encoder=True)
    b = factors_lora(folder, "mychar_b.safetensors", fn_b, metadata=meta)
    c = factors_lora(folder, "c.safetensors", random_fn(3))
    ckpt = make_checkpoint(folder, dtype="F32", seed=3)
    return run([entry(a), entry(b, 0.8), entry(c)], base=read_header(ckpt))


def doc(report: CompatReport) -> dict[str, Any]:
    return dict(compat_document(report))


def test_the_document_names_its_kind_and_schema_and_is_plain_json(report: CompatReport) -> None:
    document = doc(report)
    assert document.get("kind") == "compat"
    assert document["schema_version"] == SCHEMA_VERSION == 1
    assert document["app_version"] == anima_merger.__version__
    assert document["target_blocks"] == 28
    assert document["light"] == report.light.value
    assert document["modules_measured"] == report.modules_measured
    text = json.dumps(document, allow_nan=False)
    assert json.loads(text) == document


def test_every_lora_is_there_with_its_facts(report: CompatReport) -> None:
    items = doc(report).get("loras", [])
    assert len(items) == 3
    for item, facts in zip(items, report.loras, strict=True):
        assert item["index"] == facts.index
        assert item["name"] == facts.name
        assert item["strength"] == facts.strength
        assert item["made_for_blocks"] == facts.made_for_blocks
        assert item["remapped"] is facts.remapped
        assert item["dit_modules"] == facts.dit_modules
        assert item["dit_energy"] == facts.dit_energy
        assert item["dit_norm"] == facts.dit_norm
        assert item["text_encoder_modules"] == facts.text_encoder_modules
        assert item["text_encoder_energy"] == facts.text_encoder_energy
        assert item["kv_energy"] == facts.kv_energy and item["kv_share"] == facts.kv_share
        assert item["adaln_modules"] == facts.adaln_modules
        assert item["adaln_energy"] == facts.adaln_energy
        assert item["adaln_share"] == facts.adaln_share
        assert item["likely_triggers"] == list(facts.likely_triggers)
    assert items[0]["likely_triggers"] == ["mychar"] and items[0]["text_encoder_modules"] > 0


def measures(m: PairMeasures) -> dict[str, Any]:
    return {
        "modules": m.modules,
        "norm_a": m.norm_a,
        "norm_b": m.norm_b,
        "cosine": m.cosine,
        "overlap": m.overlap,
        "chance": m.chance,
        "overlap_adjusted": m.overlap_adjusted,
        "strength_ratio": m.strength_ratio,
    }


def test_every_pair_has_the_whole_model_blocks_components_prompt_and_text_encoder(
    report: CompatReport,
) -> None:
    items = doc(report).get("pairs", [])
    assert len(items) == len(report.pairs) == 3
    for item, pair in zip(items, report.pairs, strict=True):
        assert (item["a"], item["b"]) == (pair.a, pair.b)
        assert (item["name_a"], item["name_b"]) == (pair.name_a, pair.name_b)
        assert item["total"] == measures(pair.total)
        assert item["light"] == pair.light.value and item["verdict"] == pair.verdict
        assert item["modules_only_a"] == pair.modules_only_a
        assert item["modules_only_b"] == pair.modules_only_b
        assert [b["block"] for b in item["blocks"]] == list(range(28))
        for row, block in zip(item["blocks"], pair.blocks, strict=True):
            assert row["share_a"] == block.share_a and row["share_b"] == block.share_b
            assert row["significant"] is block.significant
            assert row["measures"] == measures(block.measures)
            for key in ("cosine_light", "overlap_light", "strength_light"):
                light = getattr(block, key)
                assert row[key] == (None if light is None else light.value)
        assert [c["component"] for c in item["components"]] == [
            c.component for c in pair.components
        ]
        assert item["components"][0]["measures"] == measures(pair.components[0].measures)
        assert item["prompt"] == {
            "share_a": pair.prompt.share_a,
            "share_b": pair.prompt.share_b,
            "measures": measures(pair.prompt.measures),
        }
        expected = None if pair.text_encoder is None else measures(pair.text_encoder)
        assert item["text_encoder"] == expected
    assert items[0]["text_encoder"] is None  # only the first LoRA has text encoder modules


def test_the_reasons_of_a_pair_and_of_the_whole_check_are_listed(report: CompatReport) -> None:
    document = doc(report)
    assert document.get("reasons")
    first = document["reasons"][0]
    reason = report.reasons[0]
    assert first == {
        "pair": None if reason.pair is None else list(reason.pair),
        "measure": reason.measure,
        "light": reason.light.value,
        "value": reason.value,
        "blocks": list(reason.blocks),
        "text": reason.text,
    }
    assert len(document["reasons"]) == len(report.reasons)
    assert document["pairs"][0]["reasons"][0]["pair"] == [0, 1]


def test_the_combined_sum_has_its_blocks_and_the_base_its_own_entry(report: CompatReport) -> None:
    document = doc(report)
    combined = document.get("combined", {})
    assert combined, "no combined entry"
    assert combined["strength_ratio"] == report.combined.strength_ratio
    assert combined["light"] == report.combined.light.value
    assert combined["total_light"] == report.combined.total_light.value  # type: ignore[union-attr]
    assert [b["block"] for b in combined["blocks"]] == list(range(28))
    row = combined["blocks"][14]
    source = report.combined.blocks[14]
    assert row["strength_ratio"] == source.strength_ratio
    assert row["relative_to_touched_base"] == source.relative_to_touched_base
    assert row["light"] == (None if source.light is None else source.light.value)
    assert document["base"] == {
        "given": True,
        "relative_to_touched_base": report.combined.relative_to_touched_base,
        "base_norm": report.combined.base_norm,
        "unread_modules": report.combined.base_unread_modules,
    }
    assert document["base"]["relative_to_touched_base"] > 0


def test_without_a_base_the_entry_is_null(folder: Path) -> None:
    a = factors_lora(folder, "p.safetensors", random_fn(1))
    b = factors_lora(folder, "q.safetensors", random_fn(2))
    document = doc(run_paths(a, b))
    assert document.get("kind") == "compat"
    assert document["base"] is None


def test_suggestions_and_findings_and_problems_are_listed(report: CompatReport) -> None:
    document = doc(report)
    assert document.get("suggestions")
    for item, s in zip(document["suggestions"], report.suggestions, strict=True):
        assert item == {
            "kind": s.kind,
            "lora": s.lora,
            "other": s.other,
            "text": s.text,
            "reliability": s.reliability.value,
            "strength": s.strength,
            "blocks": list(s.blocks),
            "weights_text": s.weights_text,
        }
    assert len(document["findings"]) == len(report.findings) > 0
    for item, f in zip(document["findings"], report.findings, strict=True):
        assert set(item) == {"code", "severity", "reliability", "message"}
        assert item["code"] == f.code.value and item["severity"] == f.level.value
        assert item["reliability"] == f.reliability.value
    assert document["problems"] == []


def unverified_pair(folder: Path) -> list[Path]:
    from tests.unit.lora_analysis_helpers import random_factors, write_factors

    paths = []
    for seed, name in ((1, "u1.safetensors"), (2, "u2.safetensors")):
        modules = {}
        for index, module in enumerate(
            ("blocks.3.self_attn.q_proj", "llm_adapter.blocks.0.self_attn.q_proj")
        ):
            down, up = random_factors(module, 2, seed * 10 + index)
            modules[module] = (down, up, None)
        paths.append(write_factors(folder / name, modules))
    return paths


def test_a_finding_keeps_its_attribution_but_only_with_the_file_name(folder: Path) -> None:
    a = factors_lora(folder, "r.safetensors", random_fn(1))
    document = doc(run_paths(a, a))
    messages = [f["message"] for f in document.get("findings", [])]
    assert any(m.startswith("'r.safetensors': this LoRA was given 2 times") for m in messages)


def test_no_folder_appears_anywhere_in_the_document(folder: Path) -> None:
    from anima_merger.core.compat_types import Light  # noqa: F401

    a = factors_lora(folder, "r2.safetensors", random_fn(1))
    u1, u2 = unverified_pair(folder)
    for paths in ((a, a), (u1, u2), (a, a, u1)):
        report = run_paths(*paths)
        text = json.dumps(doc(report))
        assert str(folder) not in text and str(folder.parent) not in text
        assert folder.name not in text
        assert not re.search(r"/[\w.-]+/[\w.-]+", text.replace("k/v", "")), text[:300]
    codes = {f["code"] for f in doc(run_paths(u1, u2))["findings"]}
    assert "lora_unverified_modules" in codes


def test_a_number_that_is_not_defined_or_not_finite_is_null(report: CompatReport) -> None:
    pair = report.pairs[0]
    broken = replace(
        pair.total, cosine=math.nan, overlap=math.inf, chance=None, strength_ratio=-math.inf
    )
    changed = replace(report, pairs=(replace(pair, total=broken), *report.pairs[1:]))
    total = doc(changed).get("pairs", [{}])[0].get("total", {})
    assert total, "no total"
    assert total.get("cosine") is None and total.get("overlap") is None
    assert total["chance"] is None and total["strength_ratio"] is None
    json.dumps(doc(changed), allow_nan=False)


def test_module_problems_are_listed_and_names_with_lone_surrogates_are_escaped(
    report: CompatReport,
) -> None:
    from anima_merger.core.compat_types import ModuleProblem

    problem = ModuleProblem(0, "a\udc80b.safetensors", "blocks.2.mlp.layer1", "has NaN")
    changed = replace(report, problems=(problem,))
    document = doc(changed)
    assert document.get("problems") == [
        {
            "lora": 0,
            "name": "a\\x80b.safetensors",
            "module": "blocks.2.mlp.layer1",
            "problem": "has NaN",
        }
    ]
    json.dumps(document, ensure_ascii=False).encode("utf-8")


def test_a_given_base_that_could_not_be_read_is_an_object_with_nulls(report: CompatReport) -> None:
    unreadable = replace(
        report,
        combined=replace(
            report.combined, relative_to_touched_base=None, base_norm=None, base_unread_modules=5
        ),
    )
    assert doc(unreadable).get("base") == {
        "given": True,
        "relative_to_touched_base": None,
        "base_norm": None,
        "unread_modules": 5,
    }


def test_the_problems_are_capped_with_their_real_count(report: CompatReport) -> None:
    from anima_merger.core.compat_export import MAX_JSON_PROBLEMS
    from anima_merger.core.compat_types import ModuleProblem

    many = tuple(
        ModuleProblem(0, "a.safetensors", f"blocks.{n}.mlp.layer1", "has NaN")
        for n in range(MAX_JSON_PROBLEMS + 25)
    )
    document = doc(replace(report, problems=many))
    assert MAX_JSON_PROBLEMS == 1000
    assert len(document["problems"]) == MAX_JSON_PROBLEMS
    assert document["problems"][-1]["module"] == f"blocks.{MAX_JSON_PROBLEMS - 1}.mlp.layer1"
    assert document["problems_total"] == MAX_JSON_PROBLEMS + 25


def test_the_total_of_the_problems_is_there_when_there_are_none(report: CompatReport) -> None:
    document = doc(report)
    assert document["problems"] == [] and document["problems_total"] == 0
