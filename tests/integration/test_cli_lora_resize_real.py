"""`anima-merger lora-resize` on a real rank-32 LoRA: the check with a CSV, then an sv_fro run.

Files are found through ANIMA_MERGER_TEST_MODELS (see `test_lora_resize_real.py`). Run it under a
memory cap.
"""

import csv
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from tests.integration.test_lora_resize_real import rank_32_lora

pytestmark = pytest.mark.integration

RULE = ["--rank-method", "sv_fro", "--rank-param", "0.95"]


def test_check_with_csv_then_a_real_sv_fro_resize_read_back_by_recipe(
    real_models_dirs: tuple[Path, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = rank_32_lora(real_models_dirs).path
    dest = tmp_path / "resized.safetensors"
    table = tmp_path / "modules.csv"
    base = ["lora-resize", str(source), "--out", str(dest), *RULE]

    assert main([*base, "--check", "--csv", str(table)]) == 0
    checked = capsys.readouterr().out
    assert "Check passed: 0 errors" in checked and not dest.exists()
    assert "Rule: sv_fro 0.95, at most 32 per module" in checked
    with table.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["module", "part", "old_rank", "new_rank", "energy_kept"]
    assert len(rows) > 1 and all(row[2] == "32" for row in rows[1:])
    assert all(1 <= int(row[3]) <= 32 for row in rows[1:])

    assert main([*base, "--no-hash"]) == 0
    out = capsys.readouterr().out
    assert f"Written: {dest}" in out and "Energy kept: " in out and "Ranks after: " in out
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraMergeRecipe)

    assert main(["recipe", str(dest)]) == 0
    assert "sv_fro" in capsys.readouterr().out
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".partial")]
