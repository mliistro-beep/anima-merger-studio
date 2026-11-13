"""The JSON document of an epoch comparison: plain types, no folder names, thresholds, nulls."""

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

import anima_merger
from anima_merger.core import compat_epochs_thresholds as thresholds
from anima_merger.core.compat_epochs_export import (
    LIMIT_NAMES,
    SCHEMA_VERSION,
    THRESHOLD_NAMES,
    epochs_document,
)
from anima_merger.core.compat_epochs_types import EpochsReport
from anima_merger.core.compat_types import ModuleProblem
from anima_merger.core.io import read_header
from anima_merger.core.safety_types import Code, Reliability, warning
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.epochs_cli_helpers import growing_training
from tests.unit.epochs_helpers import compare, entries_of

EXPECTED_THRESHOLDS = (
    "GROWTH_LIMIT", "SAME_DIRECTION_COSINE", "CONCENTRATION_FACTOR", "STABLE_DIRECTION_COSINE",
    "SMALL_MOVEMENT", "FINAL_STRENGTH_BELOW",
)  # fmt: skip
EXPECTED_LIMITS = ("MAX_CANDIDATES", "TOP_GROWING_BLOCKS")


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("epochs_export")


@pytest.fixture(scope="module")
def report(folder: Path) -> EpochsReport:
    return compare(entries_of(growing_training(folder / "plain")))


@pytest.fixture(scope="module")
def with_base(folder: Path) -> EpochsReport:
    base = make_checkpoint(folder, dtype="F32", seed=3)
    return compare(entries_of(growing_training(folder / "based")), base=read_header(base))


def doc(report: EpochsReport) -> dict[str, Any]:
    return dict(epochs_document(report))


def test_the_document_names_its_kind_and_schema_and_is_plain_json(report: EpochsReport) -> None:
    document = doc(report)
    assert document["kind"] == "compat_epochs"
    assert document["schema_version"] == SCHEMA_VERSION == 1
    assert document["app_version"] == anima_merger.__version__
    assert document["target_blocks"] == 28
    assert document["criterion"] == "ss_epoch"
    assert document["growth_unit"] == "per_epoch"
    assert document["modules_measured"] == report.modules_measured
    text = json.dumps(document, allow_nan=False)
    assert json.loads(text) == document


def test_the_keys_of_the_document_are_these(report: EpochsReport) -> None:
    assert sorted(doc(report)) == sorted(
        [
            "schema_version", "kind", "app_version", "target_blocks", "criterion", "growth_unit",
            "modules_measured", "base", "epochs", "blocks", "components", "top_growing",
            "signals", "candidates", "candidates_note", "advice", "findings", "problems",
            "thresholds", "limits",
        ]
    )  # fmt: skip


def test_every_epoch_is_there_with_its_numbers_in_order(report: EpochsReport) -> None:
    items = doc(report)["epochs"]
    assert len(items) == 5
    for item, row in zip(items, report.epochs, strict=True):
        assert item == {
            "position": row.position,
            "number": row.position + 1,
            "name": row.name,
            "epoch": row.epoch,
            "steps": row.steps,
            "norm": row.norm,
            "text_encoder_norm": row.text_encoder_norm,
            "growth": row.growth,
            "growth_unit": row.growth_unit,
            "movement": row.movement,
            "cosine_previous": row.cosine_previous,
            "cosine_final": row.cosine_final,
            "strength_equivalent_final": row.strength_equivalent_final,
            "relative_to_base": None,
        }
    assert items[0]["growth"] is None and items[0]["cosine_previous"] is None


def test_blocks_components_signals_and_candidates_are_there(report: EpochsReport) -> None:
    document = doc(report)
    assert document["blocks"] == [
        {"block": b.block, "norms": list(b.norms), "shares": list(b.shares)} for b in report.blocks
    ]
    assert len(document["blocks"]) == 28
    assert document["components"] == [
        {"component": c.component, "norms": list(c.norms)} for c in report.components
    ]
    assert document["top_growing"] == [
        {"block": g.block, "ratio": g.ratio, "first_norm": g.first_norm, "last_norm": g.last_norm}
        for g in report.top_growing
    ]
    assert document["signals"] == [
        {
            "kind": s.kind, "epochs": list(s.epochs), "blocks": list(s.blocks),
            "value": s.value, "text": s.text, "reliability": "to_verify",
        }
        for s in report.signals
    ]  # fmt: skip
    assert report.signals and report.candidates
    assert document["candidates"] == [
        {
            "position": c.position, "number": c.position + 1, "name": c.name, "epoch": c.epoch,
            "reason": c.reason, "suggested_strength": c.suggested_strength,
            "reliability": "to_verify",
        }
        for c in report.candidates
    ]  # fmt: skip
    assert document["candidates_note"] == report.candidates_note
    assert document["advice"] == report.advice


def test_reliabilities_are_certain_probable_or_to_verify(report: EpochsReport) -> None:
    signal = replace(report.signals[0], reliability=Reliability.PROBABLE)
    document = doc(replace(report, signals=(signal,)))
    assert document["signals"][0]["reliability"] == "probable"


def test_base_is_null_only_when_no_base_was_given(
    report: EpochsReport, with_base: EpochsReport
) -> None:
    assert doc(report)["base"] is None
    assert doc(with_base)["base"] == {"given": True}
    assert all(item["relative_to_base"] is not None for item in doc(with_base)["epochs"])


def test_the_judgement_thresholds_the_report_was_judged_with_are_in_the_document(
    report: EpochsReport,
) -> None:
    found = doc(report)["thresholds"]
    assert THRESHOLD_NAMES == EXPECTED_THRESHOLDS
    assert tuple(found) == THRESHOLD_NAMES
    for name in THRESHOLD_NAMES:
        assert found[name] == getattr(thresholds, name)
    assert found["GROWTH_LIMIT"] == 0.15


def test_the_counts_are_limits_and_not_thresholds(report: EpochsReport) -> None:
    document = doc(report)
    assert document["limits"] == {"MAX_CANDIDATES": 3, "TOP_GROWING_BLOCKS": 3}
    assert LIMIT_NAMES == EXPECTED_LIMITS
    assert tuple(document["limits"]) == LIMIT_NAMES
    assert not set(LIMIT_NAMES) & set(document["thresholds"])


def unnamed_constants() -> set[str]:
    """The numeric (bool included, it is an int) upper-case constants of the thresholds module
    that are in neither THRESHOLD_NAMES nor LIMIT_NAMES."""
    constants = {
        name
        for name, value in vars(thresholds).items()
        if name.isupper() and isinstance(value, int | float)
    }
    return constants - {*THRESHOLD_NAMES, *LIMIT_NAMES}


def test_every_numeric_constant_of_the_thresholds_module_is_named_in_one_tuple() -> None:
    """A constant added to `compat_epochs_thresholds` must be put in THRESHOLD_NAMES or in
    LIMIT_NAMES (and so exported), or this test fails."""
    assert unnamed_constants() == set()
    named = [*THRESHOLD_NAMES, *LIMIT_NAMES]
    assert len(named) == len(set(named))
    assert all(isinstance(getattr(thresholds, name), int | float) for name in named)


@pytest.mark.parametrize("value", [0.5, 7, True])
def test_a_new_constant_in_the_thresholds_module_would_be_caught(
    value: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(thresholds, "SOMETHING_NEW", value, raising=False)
    assert unnamed_constants() == {"SOMETHING_NEW"}


def test_undefined_and_non_finite_numbers_are_null_and_the_file_can_be_written(
    report: EpochsReport,
) -> None:
    rows = list(report.epochs)
    rows[1] = replace(rows[1], norm=math.nan, growth=math.inf, movement=None)
    blocks = (replace(report.blocks[0], norms=(math.nan, -math.inf, 1.0, 2.0, 3.0)),)
    document = doc(replace(report, epochs=tuple(rows), blocks=blocks))
    item = document["epochs"][1]
    assert (item["norm"], item["growth"], item["movement"]) == (None, None, None)
    assert document["blocks"][0]["norms"][:3] == [None, None, 1.0]
    assert json.loads(json.dumps(document, allow_nan=False)) == document


def test_the_same_report_gives_the_same_bytes(report: EpochsReport) -> None:
    first = json.dumps(doc(report), sort_keys=True)
    assert json.dumps(doc(report), sort_keys=True) == first
    stamps = {"time", "timestamp", "date", "created", "generated_at", "created_at"}
    assert not stamps & set(doc(report))


def test_no_folder_name_is_in_the_document(report: EpochsReport, folder: Path) -> None:
    text = json.dumps(doc(report))
    assert str(folder) not in text and "/" not in "".join(
        item["name"] for item in doc(report)["epochs"]
    )


def test_the_path_before_a_finding_is_replaced_by_the_file_name(report: EpochsReport) -> None:
    found = warning(Code.EPOCHS_FILE_PROBLEM, "'/home/me/run/a.safetensors': 3 modules left out")
    plain = warning(Code.EPOCHS_ORDER_GIVEN, "no path here", Reliability.PROBABLE)
    document = doc(replace(report, findings=(found, plain)))
    assert document["findings"] == [
        {
            "code": found.code.value,
            "severity": found.level.value,
            "reliability": "certain",
            "message": "'a.safetensors': 3 modules left out",
        },
        {
            "code": plain.code.value,
            "severity": plain.level.value,
            "reliability": "probable",
            "message": "no path here",
        },
    ]


def test_texts_with_lone_surrogates_are_escaped_so_the_file_can_be_saved(
    report: EpochsReport,
) -> None:
    rows = tuple(replace(row, name="a\udc80b") for row in report.epochs)
    problem = ModuleProblem(0, "f\udcff", "m\ud800", "NaN")
    signal = replace(report.signals[0], text="s\udc80")
    candidate = replace(report.candidates[0], name="c\udc80", reason="r\udc81")
    document = doc(
        replace(
            report,
            epochs=rows,
            problems=(problem,),
            signals=(signal,),
            candidates=(candidate,),
            findings=(warning(Code.EPOCHS_ORDER_GIVEN, "m\udc82"),),
        )
    )
    text = json.dumps(document, ensure_ascii=False)
    text.encode("utf-8")  # does not raise
    assert document["epochs"][0]["name"] == "a\\x80b"
    assert document["problems"] == [
        {"lora": 0, "name": "f\\xff", "module": "m\\ud800", "problem": "NaN"}
    ]
    assert document["signals"][0]["text"] == "s\\x80"
    assert (document["candidates"][0]["name"], document["candidates"][0]["reason"]) == (
        "c\\x80",
        "r\\x81",
    )
    assert document["findings"][0]["message"] == "m\\x82"
