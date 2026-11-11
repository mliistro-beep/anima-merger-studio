"""`anima-merger lora-merge` on two real LoRAs: the check, then a concat run read back by `recipe`.

Files are found through ANIMA_MERGER_TEST_MODELS (see `test_lora_merge_real.py`). Run it under a
memory cap.
"""

from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.io import read_header
from anima_merger.core.recipe import read_any_recipe
from anima_merger.core.recipe_lora_merge import LoraMergeRecipe
from tests.integration.test_lora_merge_real import two_loras

pytestmark = pytest.mark.integration


def test_check_then_concat_run_on_two_real_loras(
    real_models_dirs: tuple[Path, ...], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, second = (h.path for h in two_loras(real_models_dirs))
    dest = tmp_path / "merged.safetensors"
    base = [
        "lora-merge", "--out", str(dest),
        "--lora", str(first), "--strength", "0.4", "--lora", str(second), "--strength", "0.4",
    ]  # fmt: skip

    assert main([*base, "--check"]) == 0
    checked = capsys.readouterr().out
    assert "Check passed: 0 errors" in checked and not dest.exists()

    assert main([*base, "--no-hash"]) == 0
    out = capsys.readouterr().out
    assert f"Written: {dest}" in out and "Rank" in out
    recipe = read_any_recipe(read_header(dest))
    assert isinstance(recipe, LoraMergeRecipe) and recipe.mode == "concat"

    assert main(["recipe", str(dest)]) == 0
    shown = capsys.readouterr().out
    assert first.name in shown and second.name in shown
    assert not [p for p in tmp_path.iterdir() if p.name.endswith(".partial")]
