"""The help of `extract` explains every option and labels each claim."""

import pytest

from anima_merger import cli
from tests.unit.test_cli_help import block, exit_line, paragraph

OPTIONS = (
    "--base", "--tuned", "--out", "--rank", "--rank-method", "--rank-param", "--include",
    "--format", "--precision", "--no-hash", "--check", "--csv",
)  # fmt: skip


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["extract", "--help"]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("option", OPTIONS)
def test_every_option_is_in_the_usage_and_explained(raw: str, option: str) -> None:
    assert raw.count(option) >= 2


def test_the_introduction_says_what_it_does_and_why_the_order_matters(raw: str) -> None:
    text = paragraph(raw, "Extract a LoRA")
    assert "base" in text and "tuned" in text and "best approximation" in text
    assert "swapped" in text and "opposite" in text and "certo" in text
    assert "only read" in text


def test_the_rules_allowed_and_the_path_for_the_others_are_explained(raw: str) -> None:
    text = paragraph(raw, "Rank (--rank")
    assert "fixed" in text and "sv_ratio" in text and "sv_fro" in text
    assert "default 32" in text and "maximum" in text
    assert "sv_cumulative" in text and "sv_knee" in text
    assert "--rank 128" in text and "lora-resize" in text
    assert "da verificare su Anima" in text
    assert block(raw, "  fixed ") and block(raw, "  sv_ratio ") and block(raw, "  sv_fro ")


def test_a_fine_tune_is_not_always_a_lora_with_the_real_numbers(raw: str) -> None:
    text = paragraph(raw, "A fine-tune is not always")
    assert "17%" in text and "32%" in text and "rank 32" in text
    assert "sv_fro 0.95 with a maximum of 128 kept 32%" in text
    assert "certo" in text and "da verificare su Anima" in text


def test_a_baked_lora_is_recovered_up_to_the_bf16_rounding(raw: str) -> None:
    text = paragraph(raw, "A LoRA baked")
    assert "bf16" in text and "rounding" in text and "probabile" in text
    assert "changes the weight little" in text


def test_the_randomized_svd_and_its_limit_are_explained(raw: str) -> None:
    text = paragraph(raw, "Large modules")
    assert "randomized" in text and "90%" in text and "flat" in text and "probabile" in text


def test_identical_modules_and_what_must_match(raw: str) -> None:
    assert "left out" in paragraph(raw, "Identical modules.")
    text = paragraph(raw, "What must match.")
    assert "same generation" in text and "shapes" in text and "prefix" in text
    assert "same file twice" in text and "error" in text


def test_energy_and_the_fixed_rank_recipe(raw: str) -> None:
    text = paragraph(raw, "Energy kept.")
    assert "certo" in text and "da verificare su Anima" in text and "5 modules" in text
    assert "fixed rank" in text and "recipe does not record" in text


def test_include_format_and_precision_are_explained(raw: str) -> None:
    text = paragraph(raw, "Groups (--include")
    assert "adaln" in text and "llm_adapter" in text and "always included" in text
    assert "kohya" in paragraph(raw, "Format (--format") and "peft" in raw
    text = paragraph(raw, "Precision (--precision")
    assert "widest" in text and "no fp8" in text and "keep" in text


def test_hash_memory_and_time_are_explained(raw: str) -> None:
    assert "full extra read" in paragraph(raw, "Hash (--no-hash)")
    text = paragraph(raw, "Memory and time.")
    assert "under 1 GB (about 650 MB measured, probabile)" in text
    assert "about 2 minutes on CPU for two 4 GB checkpoints at rank 32, hashes included" in text
    assert "probabile" in text


def test_check_and_csv_are_explained(raw: str) -> None:
    check = paragraph(raw, "Check (--check)")
    assert "headers only" in check and "creates nothing" in check
    assert "at most about" in check and "identical" in check
    csv = paragraph(raw, "CSV (--csv")
    for column in ("module", "group", "block", "rank", "energy_kept", "relative_change"):
        assert column in csv
    assert "6 significant digits" in csv and "new file" in csv and "not with --check" in csv
    assert "after the LoRA" in csv


def test_the_errors_say_what_to_do(raw: str) -> None:
    text = paragraph(raw, "Errors you may meet")
    for hint in ("--base", "--rank-param", "already exists", ".csv", "--rank 128"):
        assert hint in text


def test_there_are_examples(raw: str) -> None:
    assert raw.count("anima-merger extract") >= 3


def test_the_exit_codes_each_say_their_meaning(raw: str) -> None:
    assert "no error was found" in exit_line(raw, "0")
    assert "nothing" in exit_line(raw, "1") and "CSV" in exit_line(raw, "1")
    assert "--csv with --check" in exit_line(raw, "2") and "sv_knee" in exit_line(raw, "2")
    assert "unfinished file is removed" in exit_line(raw, "130")
    assert "closed it early" in exit_line(raw, "141")
