"""`recipe` and `analyze` show the recipe of a LoRA merge, and the helpers of its result."""

import json
from pathlib import Path

import pytest

from anima_merger.cli import main
from anima_merger.core.lora_merge_result import summarize_energy
from anima_merger.core.lora_merge_tensors import ModuleEnergy
from tests.st_files import write_safetensors
from tests.unit.lora_merge_helpers import entry, make_lora, merge
from tests.unit.test_recipe_lora_merge import merge_data


def written(tmp_path: Path, **changes: object) -> Path:
    return write_safetensors(
        tmp_path / "x.safetensors",
        {"w": ("F32", (1,))},
        {"anima_merger.recipe": json.dumps(merge_data(**changes))},
    )


def test_recipe_prints_a_concat_merge(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    b = make_lora(tmp_path, "b.safetensors", seed=2)
    _, out = merge(tmp_path, [entry(a, 0.5), entry(b, -1)], file_format="peft", metadata="all")
    assert main(["recipe", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Mode: concat (the ranks side by side, nothing lost)" in text
    assert "Text encoder part: included" in text
    assert "Metadata option: all" in text and "Format: peft" in text
    assert "Precision: keep" in text
    assert "made for 28 blocks" in text and "remapped" not in text


def test_recipe_prints_an_svd_merge_without_a_measured_energy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    guessed = {**merge_data()["loras"][0], "source_assumed": True}
    path = written(tmp_path, loras=[guessed], energy_kept=None, include_text_encoder=False)
    assert main(["recipe", str(path)]) == 0
    text = capsys.readouterr().out
    assert "Mode: svd to rank 16; energy kept not measured" in text
    assert "Text encoder part: left out" in text and "(a guess from its blocks)" in text


def test_recipe_shows_raw_weights_that_do_not_fit_the_generation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lora = {**merge_data()["loras"][0], "weights": {"block_count": 28, "mystery": 1}}
    path = written(tmp_path, loras=[lora])
    assert main(["recipe", str(path)]) == 0
    assert "raw values, they do not fit the merged generation" in capsys.readouterr().out


def test_inspect_reads_the_merged_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    a = make_lora(tmp_path, "a.safetensors")
    _, out = merge(tmp_path, [entry(a)])
    assert main(["inspect", str(out)]) == 0
    assert "lora" in capsys.readouterr().out.lower()


def test_the_energy_of_a_sum_that_cancels_is_fully_kept() -> None:
    assert ModuleEnergy("m", 1, 0.0, 0.0).share == 1.0
    summary = summarize_energy([ModuleEnergy("m", 1, 0.0, 0.0)])
    assert summary.share == 1.0 and not summary.low
    assert summarize_energy([]).share == 1.0


def test_the_energy_is_weighted_by_the_size_of_each_module() -> None:
    summary = summarize_energy(
        [ModuleEnergy("big", 2, 90.0, 100.0), ModuleEnergy("small", 2, 0.5, 1.0)]
    )
    assert summary.share == pytest.approx(90.5 / 101.0)
    assert [item.module for item in summary.low] == ["small"]


def test_recipe_prints_a_resize(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from tests.unit.test_recipe_lora_resize import resize_data

    path = write_safetensors(
        tmp_path / "r.safetensors",
        {"w": ("F32", (1,))},
        {"anima_merger.recipe": json.dumps(resize_data())},
    )
    assert main(["recipe", str(path)]) == 0
    text = capsys.readouterr().out
    assert "Operation: LoRA resize" in text
    assert "Rank: sv_fro 0.95, at most 32 per module; energy kept 98.77%" in text
    assert "Source LoRA: style.safetensors" in text and "Strength" not in text
    assert "Mode:" not in text and "LoRAs, in the order given" not in text
    assert "Metadata option: first" in text and "Text encoder part: included" in text


def test_recipe_prints_a_fixed_resize_and_a_missing_energy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from tests.unit.test_recipe_lora_resize import resize_data

    data = resize_data(rank_method=None, rank_param=None, energy_kept=None, rank=16)
    path = write_safetensors(
        tmp_path / "r.safetensors",
        {"w": ("F32", (1,))},
        {"anima_merger.recipe": json.dumps(data)},
    )
    assert main(["recipe", str(path)]) == 0
    assert "Rank: fixed rank 16; energy kept not measured" in capsys.readouterr().out


def test_recipe_prints_the_rule_of_a_merge(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = written(tmp_path, rank_method="sv_cumulative", rank_param=0.9)
    assert main(["recipe", str(path)]) == 0
    text = capsys.readouterr().out
    assert "Operation: lora merge" in text
    assert "Mode: svd with a rank rule; energy kept 98.77%" in text
    assert "Rank: sv_cumulative 0.9, at most 16 per module" in text
