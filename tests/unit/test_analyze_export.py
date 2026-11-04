"""JSON and CSV exports: schema version, determinism, new files only, formula-safe cells."""

import csv
import json
from pathlib import Path

import pytest

import anima_merger
from anima_merger.core.analyze import analyze_checkpoint
from anima_merger.core.analyze_compare import compare_checkpoints
from anima_merger.core.analyze_export import (
    ANALYSIS_COLUMNS,
    COMPARISON_COLUMNS,
    SCHEMA_VERSION,
    analysis_document,
    analysis_rows,
    check_csv_destination,
    check_json_destination,
    comparison_document,
    comparison_rows,
    write_analysis_csv,
    write_comparison_csv,
    write_csv,
    write_json,
)
from anima_merger.core.io import read_header
from anima_merger.core.safe_write import SafeWriteError
from tests.unit.analyze_helpers import write_model

NAN = float("nan")


def analysis(tmp_path: Path, name: str = "m.safetensors", **options: object):  # type: ignore[no-untyped-def]
    path = write_model(tmp_path / name, **options)  # type: ignore[arg-type]
    return analyze_checkpoint(read_header(path))


def test_the_analysis_document_has_a_schema_version_and_no_time(tmp_path: Path) -> None:
    result = analysis(tmp_path, metadata={"ss_lr": "1", "title": "t"})
    document = analysis_document(result)
    assert document["schema_version"] == SCHEMA_VERSION == 1
    assert document["kind"] == "checkpoint_analysis"
    assert document["app_version"] == anima_merger.__version__
    text = json.dumps(document, sort_keys=True, allow_nan=False)
    assert "created" not in text and "utc" not in text.lower()
    assert json.dumps(analysis_document(analysis(tmp_path))) == json.dumps(
        analysis_document(analysis(tmp_path))
    )
    parsed = json.loads(text)
    assert parsed["file"]["name"] == "m.safetensors"
    assert parsed["structure"]["generation"] == "anima-2b"
    assert parsed["metadata"]["training"]["items"] == [{"key": "ss_lr", "value": "1"}]
    assert parsed["integrity"]["non_finite"] == {"total": 0, "shown": []}
    assert parsed["norms"][0]["label"] == "blocks.0"


def test_a_header_only_analysis_has_null_integrity_and_norms(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors")
    document = analysis_document(analyze_checkpoint(read_header(path), read_weights=False))
    assert document["integrity"] is None and document["norms"] is None


def test_a_rejected_file_exports_its_rejection(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors", drop={"blocks.3.mlp.layer1.weight"})
    document = analysis_document(analyze_checkpoint(read_header(path)))
    structure = document["structure"]
    assert isinstance(structure, dict)
    assert structure["rejection"]["error_type"] == "IncompleteModel"
    assert structure["missing_keys"]["total"] == 1


def test_the_recipe_of_this_app_is_in_the_document(tmp_path: Path) -> None:
    from tests.unit.merge_helpers import ckpt, merge

    _, dest = merge(
        tmp_path, [ckpt(tmp_path, "a.safetensors"), ckpt(tmp_path, "b.safetensors", seed=2)]
    )
    document = analysis_document(analyze_checkpoint(read_header(dest), read_weights=False))
    metadata = document["metadata"]
    assert isinstance(metadata, dict) and metadata["recipe"]["method"] == "weighted_sum"


def test_the_comparison_document_keeps_undefined_numbers_as_null(tmp_path: Path) -> None:
    a = write_model(
        tmp_path / "a.safetensors", fill=lambda k, s: 0.0 if k.startswith("blocks.4.") else 1.0
    )
    b = write_model(tmp_path / "b.safetensors")
    document = comparison_document(compare_checkpoints(read_header(a), read_header(b)))
    text = json.dumps(document, sort_keys=True, allow_nan=False)
    parsed = json.loads(text)
    assert parsed["schema_version"] == 1 and parsed["kind"] == "checkpoint_comparison"
    block4 = parsed["blocks"][4]
    assert block4["block"] == 4 and block4["stats"]["relative"] is None
    assert parsed["main_blocks"]["tensors"] == 560
    assert parsed["files"] == {"a": "a.safetensors", "b": "b.safetensors", "swapped": False}
    assert "created" not in text


def test_the_analysis_csv_rows_have_the_columns_and_the_norms(tmp_path: Path) -> None:
    result = analysis(tmp_path)
    assert ANALYSIS_COLUMNS == (
        "file",
        "row_type",
        "name",
        "block",
        "tensors",
        "parameters",
        "l2_norm",
    )
    dest = write_analysis_csv(result, tmp_path / "out.csv")
    rows = list(csv.DictReader(dest.read_text(encoding="utf-8").splitlines()))
    assert {r["row_type"] for r in rows} == {"group", "norm"}
    block0 = next(r for r in rows if r["row_type"] == "norm" and r["name"] == "blocks.0")
    assert block0["block"] == "0" and float(block0["l2_norm"]) > 0
    assert {r["file"] for r in rows} == {"m.safetensors"}
    assert (
        next(r for r in rows if r["row_type"] == "group" and r["name"] == "blocks")["l2_norm"] == ""
    )


def test_the_comparison_csv_has_one_row_per_level_and_names_are_formula_safe(
    tmp_path: Path,
) -> None:
    a = write_model(tmp_path / "=a.safetensors", blocks=40)
    b = write_model(tmp_path / "b.safetensors", blocks=28)
    comparison = compare_checkpoints(read_header(a), read_header(b))
    rows = comparison_rows(comparison)
    written = write_comparison_csv(comparison, tmp_path / "cmp.csv")
    header = written.read_text(encoding="utf-8").splitlines()[0]
    assert header == ",".join(COMPARISON_COLUMNS)
    assert COMPARISON_COLUMNS[:3] == ("file_a", "file_b", "swapped")
    assert all(len(row) == len(COMPARISON_COLUMNS) for row in rows)
    assert rows[0][0] == "'=a.safetensors"
    levels = {row[3] for row in rows}
    assert levels == {
        "main_blocks",
        "extras",
        "block",
        "block_component",
        "component",
        "group",
        "unmatched",
    }
    unmatched = [row for row in rows if row[3] == "unmatched"]
    assert any("inserted_block" in row for row in unmatched)


def test_destinations_are_new_files_with_the_right_suffix(tmp_path: Path) -> None:
    existing = tmp_path / "x.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(SafeWriteError):
        check_json_destination(existing)
    with pytest.raises(SafeWriteError):
        check_json_destination(tmp_path / "x.csv")
    with pytest.raises(SafeWriteError):
        check_csv_destination(tmp_path / "x.json")
    assert check_json_destination(tmp_path / "new.json") == tmp_path / "new.json"


def test_an_existing_file_is_never_overwritten_by_the_writers(tmp_path: Path) -> None:
    existing = tmp_path / "x.json"
    existing.write_text("keep", encoding="utf-8")
    with pytest.raises(SafeWriteError):
        write_json({"a": 1}, existing)
    assert existing.read_text(encoding="utf-8") == "keep"
    done = write_json({"b": 2, "a": 1}, tmp_path / "new.json")
    assert done.read_text(encoding="utf-8") == '{\n  "a": 1,\n  "b": 2\n}\n'
    csv_done = write_csv(("c",), [["1"]], tmp_path / "t.csv")
    assert csv_done.read_bytes() == b"c\r\n1\r\n"


def test_a_block_with_nothing_to_compare_is_null_in_the_json(tmp_path: Path) -> None:
    a = write_model(tmp_path / "a.safetensors", blocks=40)
    b = write_model(tmp_path / "b.safetensors", blocks=28)
    document = comparison_document(compare_checkpoints(read_header(a), read_header(b)))
    blocks = document["blocks"]
    assert (
        isinstance(blocks, list)
        and blocks[2]["stats"] is None
        and blocks[2]["source_block"] is None
    )


def test_a_header_only_analysis_has_group_rows_and_no_norm_rows(tmp_path: Path) -> None:
    path = write_model(tmp_path / "m.safetensors")
    rows = analysis_rows(analyze_checkpoint(read_header(path), read_weights=False))
    assert {row[1] for row in rows} == {"group"}


SECRET = "secret_folder_xyz"


def test_no_export_holds_a_folder_name(tmp_path: Path) -> None:
    folder = tmp_path / SECRET
    folder.mkdir()
    ok = write_model(folder / "ok.safetensors")
    broken = write_model(folder / "broken.safetensors", drop={"blocks.3.mlp.layer1.weight"})
    other = write_model(folder / "other.safetensors")
    documents = [
        analysis_document(analyze_checkpoint(read_header(ok))),
        analysis_document(analyze_checkpoint(read_header(broken))),
        comparison_document(compare_checkpoints(read_header(ok), read_header(other))),
    ]
    rows = [
        *analysis_rows(analyze_checkpoint(read_header(broken))),
        *comparison_rows(compare_checkpoints(read_header(ok), read_header(other))),
    ]
    for document in documents:
        assert SECRET not in json.dumps(document) and str(tmp_path) not in json.dumps(document)
    assert not any(SECRET in cell for row in rows for cell in row)
    rejected = documents[1]["structure"]
    assert isinstance(rejected, dict) and "missing" in rejected["rejection"]["message"]


def test_values_too_large_for_float32_are_in_the_integrity_part_of_the_json(
    tmp_path: Path,
) -> None:
    path = write_model(
        tmp_path / "wide.safetensors",
        dtype="F64",
        fill=lambda key, shape: 1e300 if key == "blocks.3.mlp.layer1.weight" else 1.0,
    )
    integrity = analysis_document(analyze_checkpoint(read_header(path)))["integrity"]
    assert isinstance(integrity, dict)
    assert integrity["too_large"] == {"total": 1, "shown": ["net.blocks.3.mlp.layer1.weight"]}
    assert integrity["too_large_values"] > 0


def test_after_a_swap_the_json_and_the_csv_say_which_file_is_which(tmp_path: Path) -> None:
    small = write_model(tmp_path / "small.safetensors", blocks=28)
    big = write_model(tmp_path / "big.safetensors", blocks=40)
    comparison = compare_checkpoints(read_header(small), read_header(big))
    document = comparison_document(comparison)
    assert document["files"] == {"a": "big.safetensors", "b": "small.safetensors", "swapped": True}
    assert document["a"] == {"generation": "anima-2.9b", "block_count": 40}
    assert document["b"] == {"generation": "anima-2b", "block_count": 28}
    rows = comparison_rows(comparison)
    assert {tuple(row[:3]) for row in rows} == {("big.safetensors", "small.safetensors", "true")}
    straight = comparison_rows(compare_checkpoints(read_header(big), read_header(small)))
    assert {row[2] for row in straight} == {"false"}
