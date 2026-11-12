"""`anima-merger extract` on the real pair base v1.0 and aesthetic v1.1.

Files are found through ANIMA_MERGER_TEST_MODELS (see `test_lora_extract_real.py`; skipped when
the two are not there). Run it under a memory cap: it reads each checkpoint once for the scan and
once for the writing and takes about two minutes.
"""

import csv
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_extract import LoraExtractRecipe
from tests.integration.test_lora_extract_real import pair_of

pytestmark = pytest.mark.integration

RANK = 4
COLUMNS = ["module", "group", "block", "rank", "energy_kept", "relative_change"]


def test_check_then_a_real_rank_4_extraction_with_csv_read_back_by_recipe(
    real_models_dirs: tuple[Path, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, tuned = pair_of(real_models_dirs)
    dest = tmp_path / "diff.safetensors"
    table = tmp_path / "modules.csv"
    argv = ["extract", "--base", str(base.path), "--tuned", str(tuned.path), "--out", str(dest)]

    assert main([*argv, "--rank", str(RANK), "--check"]) == 0
    checked = capsys.readouterr().out
    assert "Check passed: 0 errors" in checked and not dest.exists()
    assert "Candidate modules: 280" in checked and "Ranks: min 4, median 4, max 4" in checked
    assert "Size of the LoRA: at most about " in checked and "Disk space:" in checked
    assert "prefix net." in checked and "prefix model.diffusion_model." in checked

    assert main([*argv, "--rank", str(RANK), "--csv", str(table)]) == 0
    out = capsys.readouterr().out
    assert f"Written: {dest}" in out and f"CSV written: {table}" in out
    assert "Modules: 280 extracted of 280 candidates; 0 identical" in out
    assert "Energy kept: " in out and "Blocks that changed most" in out
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == COLUMNS and len(rows) - 1 == 280
    assert all(row[3] == str(RANK) and row[1] == "attn_mlp" for row in rows[1:])
    assert all(0.0 < float(row[4]) <= 1.0 and float(row[5]) > 0.0 for row in rows[1:])

    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraExtractRecipe) and recipe.energy_kept is None
    assert recipe.base.sha256 is not None and recipe.tuned.sha256 is not None
    assert main(["recipe", str(dest)]) == 0
    shown = capsys.readouterr().out
    assert base.path.name in shown and tuned.path.name in shown
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".partial")]
