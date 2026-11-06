"""`recipe` and `analyze` show the recipe of a bake instead of failing."""

from pathlib import Path

import pytest

from anima_merger.cli import main
from tests.unit.bake_helpers import bake, default_weights, entry, make_checkpoint, make_lora


@pytest.fixture
def baked(tmp_path: Path) -> Path:
    ckpt = make_checkpoint(tmp_path, "base.safetensors")
    lora = make_lora(tmp_path, "style.safetensors")
    weights = default_weights(ckpt).with_block(2, 0.5)
    _, out = bake(tmp_path, ckpt, [entry(ckpt, lora, -0.5, weights)])
    return out


def test_recipe_prints_the_bake(baked: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["recipe", str(baked)]) == 0
    out = capsys.readouterr().out
    assert "Operation: bake" in out
    assert "Checkpoint: base.safetensors" in out and "28 blocks" in out
    assert "LoRA 1: style.safetensors" in out
    assert "strength -0.5" in out
    assert "made for 28 blocks" in out
    assert "Precision: keep" in out and "Output prefix: net." in out
    assert "block 2" in out or "2=" in out
    assert "App version: " in out and "recipe schema 2" in out


def test_recipe_shows_a_remapped_lora_and_a_guess(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ckpt = make_checkpoint(tmp_path, "base.safetensors", blocks=40)
    lora = make_lora(tmp_path, "small.safetensors", blocks=28)
    _, out = bake(tmp_path, ckpt, [entry(ckpt, lora)])
    assert main(["recipe", str(out)]) == 0
    text = capsys.readouterr().out
    assert "made for 28 blocks, remapped to 40" in text
    assert "guess" in text


def test_analyze_names_the_bake_sources(baked: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["analyze", str(baked)]) == 0
    out = capsys.readouterr().out
    assert "method bake" in out
    assert "checkpoint: base.safetensors" in out and "LoRA 1: style.safetensors" in out


def test_recipe_shows_raw_weights_that_do_not_fit_the_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from tests.st_files import write_safetensors
    from tests.unit.test_recipe_bake import bake_data

    lora = {**bake_data()["loras"][0], "weights": {"block_count": 28, "mystery": 1}}
    text = json.dumps(bake_data(loras=[lora]))
    path = write_safetensors(
        tmp_path / "x.safetensors", {"w": ("F32", (1,))}, {"anima_merger.recipe": text}
    )
    assert main(["recipe", str(path)]) == 0
    assert "Weights (raw values, they do not fit the checkpoint)" in capsys.readouterr().out
