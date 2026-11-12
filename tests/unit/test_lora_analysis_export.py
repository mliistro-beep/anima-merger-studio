"""The JSON document of a LoRA analysis."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

import anima_merger
from anima_merger.core.io import read_header
from anima_merger.core.lora_analysis import analyze_lora
from anima_merger.core.lora_analysis_export import LORA_SCHEMA_VERSION, lora_analysis_document
from anima_merger.core.lora_analysis_types import MODULE_COLUMNS, LoraAnalysis
from anima_merger.core.recipe import RECIPE_KEY
from tests.unit.cli_analyze_lora_helpers import declared_metadata, make_loha, make_lora


def analysis_of(path: Path, **kwargs: object) -> LoraAnalysis:
    return analyze_lora(read_header(path), **kwargs)  # type: ignore[arg-type]


def document(path: Path, **kwargs: object) -> dict[str, object]:
    return lora_analysis_document(analysis_of(path, **kwargs))


@pytest.fixture
def rich(tmp_path: Path) -> Path:
    return make_lora(tmp_path, text_encoder=True, metadata=declared_metadata())


def test_the_document_has_its_own_kind_and_schema_version(rich: Path) -> None:
    doc = document(rich)
    assert doc["kind"] == "lora" and doc["schema_version"] == LORA_SCHEMA_VERSION == 1
    assert doc["app_version"] == anima_merger.__version__


def test_the_file_generation_and_network_are_in_the_document(rich: Path) -> None:
    analysis = analysis_of(rich)
    doc = lora_analysis_document(analysis)
    file = doc["file"]
    assert isinstance(file, dict)
    assert file["name"] == "acl-lora.safetensors" and file["size_bytes"] == analysis.size_bytes
    assert file["tensor_count"] == analysis.tensor_count and file["format"] == "kohya"
    assert file["variants"] == [] and file["anima_modules"] == analysis.anima_modules
    generation = doc["generation"]
    assert isinstance(generation, dict)
    assert (generation["blocks"], generation["how"], generation["flagged"]) == (28, "guess", True)
    assert generation["reliability"] == "to_verify" and generation["notes"]
    network = doc["network"]
    assert isinstance(network, dict)
    assert network["dim_declared"] is None or isinstance(network["dim_declared"], int)
    assert "alpha_matches" in network and "alpha_min" in network


def test_every_module_row_has_every_column_with_its_measures(rich: Path) -> None:
    analysis = analysis_of(rich)
    doc = lora_analysis_document(analysis)
    rows = doc["modules"]
    assert isinstance(rows, list) and len(rows) == len(analysis.modules) == 644
    first = rows[0]
    assert set(MODULE_COLUMNS) <= set(first) and "problem" in first and "alpha_source" in first
    source = analysis.modules[0]
    assert first["module"] == source.module and first["rank"] == source.rank
    assert first["norm"] == source.norm and first["effective_rank_90"] == source.effective_rank_90
    assert doc["ranks"] == {
        "minimum": 4,
        "median": 4.0,
        "maximum": 4,
        "counts": [{"rank": 4, "modules": 644}],
    }
    groups = doc["groups"]
    assert isinstance(groups, list) and {g["group"] for g in groups} >= {"blocks", "text_encoder"}


def test_the_weight_measures_cells_and_text_encoder_are_there(rich: Path) -> None:
    analysis = analysis_of(rich)
    assert analysis.weights is not None
    weights = lora_analysis_document(analysis)["weights"]
    assert isinstance(weights, dict)
    assert weights["block_count"] == 28 and weights["dit_norm"] == analysis.weights.dit_norm
    assert weights["text_encoder"] == {
        "modules": analysis.weights.text_encoder.modules,
        "energy": analysis.weights.text_encoder.energy,
        "norm": analysis.weights.text_encoder.norm,
    }
    cells = weights["cells"]
    assert isinstance(cells, list) and len(cells) == len(analysis.weights.cells)
    assert set(cells[0]) == {
        "block",
        "component",
        "target_group",
        "modules",
        "energy",
        "norm",
        "share",
    }
    assert set(weights["negligible"]) == {"total", "shown"}
    assert "zero_modules" in weights and "near_zero_threshold" in weights


def test_header_only_gives_null_weights_and_null_measures(tmp_path: Path) -> None:
    doc = document(make_lora(tmp_path), read_weights=False)
    assert doc["weights"] is None
    rows = doc["modules"]
    assert isinstance(rows, list)
    assert all(r["norm"] is None and r["effective_rank_95"] is None for r in rows)


def test_a_number_that_is_not_defined_is_null_and_nan_never_reaches_the_json(rich: Path) -> None:
    analysis = analysis_of(rich)
    broken = replace(analysis.modules[0], norm=math.nan, energy=math.inf, problem="cannot be read")
    doc = lora_analysis_document(replace(analysis, modules=(broken, *analysis.modules[1:])))
    rows = doc["modules"]
    assert isinstance(rows, list)
    first = rows[0]
    assert (
        first["norm"] is None and first["energy"] is None and first["problem"] == "cannot be read"
    )
    text = json.dumps(doc, allow_nan=False, sort_keys=True)
    assert json.loads(text) == doc


def test_the_document_is_plain_json_that_round_trips(rich: Path) -> None:
    doc = document(rich)
    assert json.loads(json.dumps(doc, allow_nan=False, sort_keys=True)) == doc


def test_findings_carry_code_severity_reliability_and_message(tmp_path: Path) -> None:
    path = make_lora(tmp_path, "Anima-TURBO-lora.safetensors")
    doc = document(path, read_weights=False)
    findings = doc["findings"]
    assert isinstance(findings, list)
    turbo = next(f for f in findings if f["code"] == "turbo_lora")
    assert turbo["severity"] == "warning" and turbo["reliability"] == "probable"
    assert turbo["message"]
    assert doc["turbo"] == {
        "source": "file name",
        "key": None,
        "in_key": False,
        "sources": [],
        "unreadable": False,
    }


def test_no_turbo_sign_is_null(rich: Path) -> None:
    assert document(rich)["turbo"] is None


def test_every_training_setting_is_there_with_its_state(rich: Path) -> None:
    training = document(rich)["training"]
    assert isinstance(training, dict)
    by_key = {s["key"]: s for s in training["training"]}
    assert by_key["ss_optimizer"] == {
        "key": "ss_optimizer",
        "value": "AdamW8bit",
        "state": "ok",
    }
    assert by_key["ss_epoch"]["state"] == "not_readable" and by_key["ss_epoch"]["value"] is None
    assert by_key["ss_training_comment"]["state"] == "shortened"
    assert training["reliability"] == "probable"
    assert [s["key"] for s in training["noise"]] == ["ss_noise_offset"]
    assert "ss_sd_model_name" in [s["key"] for s in training["base_model"]]
    assert training["other_keys"]["total"] == 2
    times = training["times"]
    assert times["duration_seconds"] == 3600.0
    assert times["started"]["value"].endswith("Z")
    assert training["dataset"]["folders_total"] == 2
    assert training["dataset"]["folders"][0]["folder"]


def test_the_tags_hold_twenty_per_folder_and_the_trigger_candidates(rich: Path) -> None:
    tags = document(rich)["tags"]
    assert isinstance(tags, dict)
    assert tags["state"] == "ok" and tags["folders_total"] == 2
    folder = next(f for f in tags["folders"] if f["folder"] == "10_acl")
    assert len(folder["tags"]) == 20 and folder["tag_total"] == 30
    assert folder["images"] == 20 and folder["images_estimated"] is False
    assert folder["tags"][0] == {"tag": "1girl", "count": 20}
    likely = next(c for c in tags["candidates"] if c["kind"] == "likely_trigger")
    assert likely["tag"] == "acl" and likely["matched_in"] == "output name"
    assert set(likely) == {
        "tag",
        "folder",
        "count",
        "images",
        "fraction",
        "kind",
        "matched_in",
        "images_estimated",
    }
    assert tags["candidates_total"] == len(tags["candidates"])


def test_a_file_without_tags_says_so(tmp_path: Path) -> None:
    tags = document(make_lora(tmp_path), read_weights=False)["tags"]
    assert isinstance(tags, dict) and tags["state"] == "absent" and tags["folders"] == []


def test_the_recipe_of_this_app_is_in_the_metadata_part(tmp_path: Path) -> None:
    from tests.unit.lora_merge_helpers import entry, merge
    from tests.unit.lora_merge_helpers import make_lora as make_source

    sources = [entry(make_source(tmp_path, f"{n}.safetensors", seed=n)) for n in (1, 2)]
    _, merged = merge(tmp_path, sources)
    metadata = document(merged, read_weights=False)["metadata"]
    assert isinstance(metadata, dict)
    assert isinstance(metadata["recipe"], dict) and metadata["recipe"]["loras"]
    assert metadata["recipe_problem"] is None
    broken = make_lora(tmp_path, "broken.safetensors", metadata={RECIPE_KEY: "{nope"})
    problem = document(broken, read_weights=False)["metadata"]
    assert isinstance(problem, dict)
    assert problem["recipe"] is None and problem["recipe_problem"]
    assert set(problem["training"]) == {"total", "items"}


def test_a_variant_has_the_header_facts_and_the_note(tmp_path: Path) -> None:
    doc = document(make_loha(tmp_path))
    file = doc["file"]
    assert isinstance(file, dict) and file["variants"] == ["LoHa"]
    assert doc["modules"] == [] and doc["weights"] is None and doc["generation"] is None
    assert doc["ranks"] is None and doc["network"] is None
    assert "plain" in str(doc["weights_note"]) and doc["groups"] == []


def test_a_plain_lora_has_no_weights_note(rich: Path) -> None:
    assert document(rich)["weights_note"] is None


def test_a_file_name_with_a_lone_surrogate_is_escaped(tmp_path: Path) -> None:
    analysis = replace(analysis_of(make_lora(tmp_path), read_weights=False), file_name="a\udc80b")
    doc = lora_analysis_document(analysis)
    file = doc["file"]
    assert isinstance(file, dict) and file["name"] == "a\\x80b"
    json.dumps(doc, ensure_ascii=False).encode("utf-8")


def test_no_absolute_path_appears_anywhere_in_the_document(tmp_path: Path) -> None:
    from anima_merger.core.recipe import RECIPE_KEY

    metadata = declared_metadata() | {RECIPE_KEY: "{nope", "ss_output_name": "Anima-turbo"}
    paths = [
        make_lora(tmp_path, "Anima-TURBO-lora.safetensors", text_encoder=True, metadata=metadata),
        make_lora(tmp_path / "sub", "o.safetensors", blocks=40),
        make_loha(tmp_path / "other"),
    ]
    for path in paths:
        doc = document(path)
        dumped = json.dumps(doc, ensure_ascii=False)
        assert str(tmp_path) not in dumped and str(path.parent) not in dumped
    findings = document(paths[0])["findings"]
    assert isinstance(findings, list) and findings
    assert all(not f["message"].startswith(("'", '"')) for f in findings)


def test_the_terminal_findings_keep_their_path_prefix(tmp_path: Path) -> None:
    analysis = analysis_of(make_lora(tmp_path, "Anima-TURBO-lora.safetensors"), read_weights=False)
    assert analysis.findings and all(str(tmp_path) in f.message for f in analysis.findings)
