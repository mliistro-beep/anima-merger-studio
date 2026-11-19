"""What the Extract LoRA page checks before it runs: each problem with its field and its words."""

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.lora_extract_form import LoraExtractForm
from anima_merger.viewmodel.lora_extract_validation import validate_form
from tests.synthetic import write_checkpoint


@pytest.fixture
def models(tmp_path: Path) -> tuple[Path, Path]:
    folder = tmp_path / "models"
    folder.mkdir()
    return (
        write_checkpoint(folder / "a.safetensors", blocks=28),
        write_checkpoint(folder / "b.safetensors", blocks=28),
    )


def good(tmp_path: Path, models: tuple[Path, Path], **changes: Any) -> LoraExtractForm:
    form = LoraExtractForm(
        base=str(models[0]), tuned=str(models[1]), out=str(tmp_path / "out.safetensors")
    )
    return replace(form, **changes)


def fields(problems: tuple[FormProblem, ...]) -> list[str]:
    return [problem.field for problem in problems]


def test_a_good_form_has_no_problem(tmp_path: Path, models: tuple[Path, Path]) -> None:
    assert validate_form(good(tmp_path, models), 28, 28) == ()


def test_an_empty_form_says_what_to_choose_in_the_order_of_the_page() -> None:
    problems = validate_form(LoraExtractForm(), None, None)

    assert fields(problems) == ["base", "tuned", "out"]
    assert problems[0].text == "Choose the base checkpoint: the model you start from."
    assert "the model trained or merged from the base" in problems[1].text


def test_a_checkpoint_not_read_yet_is_a_problem_of_its_field(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    problems = validate_form(good(tmp_path, models), 28, None)

    assert fields(problems) == ["tuned"]
    assert problems[0].text.startswith("The tuned checkpoint cannot be used yet.")
    base_problem = validate_form(good(tmp_path, models), None, 28)[0]
    assert base_problem.text.startswith("The base checkpoint cannot be used yet.")


def test_a_missing_file_is_named_by_its_field(tmp_path: Path, models: tuple[Path, Path]) -> None:
    form = good(tmp_path, models, base=str(tmp_path / "none.safetensors"))

    problems = validate_form(form, None, 28)

    assert fields(problems) == ["base"] and problems[0].text.startswith("Base checkpoint: ")


def test_the_same_file_twice_is_refused(tmp_path: Path, models: tuple[Path, Path]) -> None:
    problems = validate_form(good(tmp_path, models, tuned=str(models[0])), 28, 28)

    assert fields(problems) == ["tuned"]
    assert "the same file, so their difference is zero" in problems[0].text


def test_the_same_file_by_a_link_is_refused_too(tmp_path: Path, models: tuple[Path, Path]) -> None:
    link = tmp_path / "models" / "link.safetensors"
    os.symlink(models[0], link)

    problems = validate_form(good(tmp_path, models, tuned=str(link)), 28, 28)

    assert "tuned" in fields(problems)
    assert any("the same file" in problem.text for problem in problems)


def test_two_generations_are_refused(tmp_path: Path, models: tuple[Path, Path]) -> None:
    problems = validate_form(good(tmp_path, models), 28, 40)

    assert fields(problems) == ["tuned"]
    assert problems[0].text == (
        "The tuned checkpoint has 40 blocks and the base checkpoint 28: a LoRA holds the "
        "difference between the same layers, and two generations do not have the same layers. "
        "Choose two checkpoints of the same generation."
    )


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"rank": "0"}, "rank"),
        ({"rank_method": "sv_knee", "rank_param": "1"}, "rank-method"),
        ({"rank_method": "sv_fro"}, "rank-param"),
        ({"file_format": "x"}, "format"),
        ({"precision": "fp8"}, "precision"),
    ],
)
def test_a_value_the_command_refuses_is_a_problem_of_its_field(
    tmp_path: Path, models: tuple[Path, Path], changes: dict[str, str], field: str
) -> None:
    assert fields(validate_form(good(tmp_path, models, **changes), 28, 28)) == [field]


def test_a_rank_rule_with_its_number_is_fine(tmp_path: Path, models: tuple[Path, Path]) -> None:
    form = good(tmp_path, models, rank="", rank_method="sv_fro", rank_param="0.95")

    assert validate_form(form, 28, 28) == ()


def test_the_table_must_be_a_new_csv_and_not_the_output(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    taken = tmp_path / "taken.csv"
    taken.write_text("x", encoding="utf-8")

    same = validate_form(good(tmp_path, models, csv=str(tmp_path / "out.safetensors")), 28, 28)
    exists = validate_form(good(tmp_path, models, csv=str(taken)), 28, 28)
    fine = validate_form(good(tmp_path, models, csv=str(tmp_path / "new.csv")), 28, 28)

    assert fields(same) == ["csv"] and "must not be the output LoRA file" in same[0].text
    assert fields(exists) == ["csv"] and exists[0].text.startswith("The table file cannot be used")
    assert fine == ()


def test_the_output_must_be_new_and_not_a_checkpoint(
    tmp_path: Path, models: tuple[Path, Path]
) -> None:
    over_source = validate_form(good(tmp_path, models, out=str(models[1])), 28, 28)

    assert fields(over_source) == ["out"]
    assert over_source[0].text.startswith("The output file cannot be used.")
