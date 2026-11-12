"""`anima-merger analyze` on real LoRAs (read only).

Files come from ANIMA_MERGER_TEST_MODELS (a test is skipped when its file is not there): the
character LoRA `acl` (rank 32, trigger in the output name) and the style LoRA `fantastyle` (with
a text encoder part). Run it under a memory cap; the outputs go to the pytest folder.
"""

import csv
import json
from pathlib import Path

import pytest

from anima_merger.cli import main
from tests.integration.test_lora_analysis_real import ACL, FANTASTYLE, header_named

pytestmark = pytest.mark.integration

MODULES = 280


def test_analyze_acl_prints_the_report_and_writes_json_and_csv(
    real_models_dirs: tuple[Path, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = header_named(real_models_dirs, ACL).path
    out_json, out_csv = tmp_path / "acl.json", tmp_path / "acl.csv"
    assert main(["analyze", str(path), "--json", str(out_json), "--csv", str(out_csv)]) == 0
    out = capsys.readouterr().out
    assert f"File: {ACL}" in out and "Format: kohya" in out
    assert f"Modules: {MODULES} in total" in out and "Rank: min 32, median 32, max 32" in out
    assert "Declared in the metadata" in out and "dim 32 (matches)" in out
    assert "Share of the DiT energy per block" in out and "Effective rank" in out
    assert out.count("\n    block ") == 28
    assert "likely trigger: 'acl'" in out and "output name" in out
    assert f"Written: {out_json}" in out and f"Written: {out_csv}" in out

    document = json.loads(out_json.read_text(encoding="utf-8"))
    assert document["kind"] == "lora" and document["schema_version"] == 1
    assert len(document["modules"]) == MODULES and document["weights"]["block_count"] == 28
    assert any(
        c["tag"] == "acl" and c["kind"] == "likely_trigger" for c in document["tags"]["candidates"]
    )
    with out_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == MODULES + 1 and rows[0][0] == "module"
    assert all(row[7] and row[9] for row in rows[1:])  # norm and effective rank 90 are known
    assert [p for p in tmp_path.iterdir() if p.name.endswith(".partial")] == []


def test_analyze_fantastyle_shows_the_text_encoder_line(
    real_models_dirs: tuple[Path, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    path = header_named(real_models_dirs, FANTASTYLE).path
    assert main(["analyze", str(path)]) == 0
    out = capsys.readouterr().out
    assert "text encoder norm" in out and "(196 modules)" in out
    assert "ss_text_encoder_lr: [1, 1]" in out and "resolution: 1024x1024" in out
    assert "likely trigger: 'fantastyle'" in out


def test_analyze_acl_header_only_reads_no_weights(
    real_models_dirs: tuple[Path, ...], capsys: pytest.CaptureFixture[str]
) -> None:
    path = header_named(real_models_dirs, ACL).path
    assert main(["analyze", str(path), "--header-only"]) == 0
    out = capsys.readouterr().out
    assert "Weights: not read (--header-only)" in out and "DiT norm" not in out
