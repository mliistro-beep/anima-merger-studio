"""The help of `compat-fix` explains every option and labels each claim."""

import pytest

from anima_merger import cli
from anima_merger.core.compat_fix_thresholds import (
    LOW_REMAINING,
    MAX_FIX_RANK,
    PAPER_SOFT_AMOUNT,
    SAME_SEED_MEASURE,
)
from anima_merger.core.compat_verdict import FIX_MAX_COSINE
from tests.unit.test_cli_help import block, exit_line, paragraph

OPTIONS = (
    "--keep", "--fix", "--out", "--side", "--amount", "--directions", "--blocks", "--precision",
    "--metadata", "--no-hash", "--keep-source-blocks", "--fix-source-blocks", "--check", "--json",
)  # fmt: skip


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["compat-fix", "--help"]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("option", OPTIONS)
def test_every_option_is_in_the_usage_and_explained(raw: str, option: str) -> None:
    assert raw.count(option) >= 2


def test_the_command_is_in_the_list_of_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "compat-fix" in out and "fix the conflict between two LoRAs" in out


def test_the_introduction_says_what_it_does_and_that_sources_are_only_read(raw: str) -> None:
    text = paragraph(raw, "Fix the conflict between two LoRAs.")
    assert "--keep" in text and "--fix" in text and "again as a new file" in text
    assert "NP-LoRA" in text and "only read" in text and "ever overwritten" in text


def test_when_to_use_it_names_compat_the_generation_and_the_epochs(raw: str) -> None:
    text = paragraph(raw, "When to use it.")
    assert "anima-merger compat" in text and "yellow or red" in text
    assert "one generation" in text and "no remap" in text and "anima-merger remap" in text
    assert "two epochs of one training" in text and f"{LOW_REMAINING:.0%}" in text


def test_the_sides_are_explained_with_the_measure_quoted_from_the_core(raw: str) -> None:
    assert SAME_SEED_MEASURE in " ".join(raw.split())
    text = paragraph(raw, "Side (--side")
    assert "up matrices" in text and "down matrices" in text
    assert "probabile" in text and "same seed" in text and "default" in text
    assert "certo" in text and "full amount" in text


def test_the_amount_quotes_the_paper_value_and_says_it_is_to_verify(raw: str) -> None:
    text = paragraph(raw, "Amount (--amount")
    assert f"{PAPER_SOFT_AMOUNT:.2f}" in text and "soft projection" in text
    assert "SDXL" in text and "da verificare su Anima" in text
    assert "0 changes nothing" in text and "1 removes all" in text


def test_the_directions_and_the_blocks_are_explained(raw: str) -> None:
    text = paragraph(raw, "Directions (--directions")
    assert f"1 to {MAX_FIX_RANK}" in text and "strongest" in text
    blocks = paragraph(raw, "Blocks (--blocks")
    assert "0-13,20" in blocks and "inclusive" in blocks and "copied" in blocks
    assert "do NOT go to 0" in blocks and "certo" in blocks


def test_what_is_certain_and_what_is_to_verify_are_separated(raw: str) -> None:
    text = paragraph(raw, "What is certain")
    assert "certo" in text and "da verificare su Anima" in text
    assert "images" in text and "test image" in text and "anima-merger compat" in text


def test_the_report_check_and_json_are_explained(raw: str) -> None:
    check = paragraph(raw, "Check (--check).")
    assert "creates nothing" in check and "one pass" in check and "--out is still required" in check
    report = paragraph(raw, "The report.")
    assert "cosine" in report and "overlap" in report and "remains" in report
    assert "each block" in report
    json = paragraph(raw, "JSON (--json")
    assert "new file ending in .json" in json and "never overwritten" in json
    assert "also with --check" in json and "the LoRA stays" in json


def test_metadata_precision_generation_and_hash_are_explained(raw: str) -> None:
    for mode in ("first", "merged", "minimal", "all"):
        assert block(raw, f"  {mode} ")
    assert "merged is the safest choice" in paragraph(raw, "Metadata (--metadata")
    assert "There is no fp8" in paragraph(raw, "Precision (--precision")
    generation = paragraph(raw, "Generation (--keep-source-blocks")
    assert "stamp" in generation and "guess" in generation and "probabile" in generation
    assert "Hash (--no-hash)" in raw and "same content" in paragraph(raw, "Hash (--no-hash)")


def test_the_space_line_says_the_size_is_exact_and_needs_no_check(raw: str) -> None:
    text = paragraph(raw, "Disk space.")
    assert "exact size" in text and "headers" in text and "no factor is read" in text
    assert "estimate" not in text and "at most" not in text


def test_check_says_it_does_not_find_two_files_with_the_same_content(raw: str) -> None:
    text = paragraph(raw, "Check (--check).")
    assert "does not compute the hash" in text
    assert "two different files with identical content" in text
    assert "Check passed" in text and "refuses them" in text and "same content" in text


def test_the_help_says_compat_does_not_offer_the_fix_for_nearly_identical_loras(raw: str) -> None:
    text = paragraph(raw, "When to use it.")
    assert f"total cosine of the pair is above {FIX_MAX_COSINE}" in text
    assert "compat does not offer" in text and "this command runs for any pair" in text


def test_the_130_exit_code_says_what_stays_when_it_comes_after_the_lora(raw: str) -> None:
    text = exit_line(raw, "130")
    assert "unfinished file is removed" in text
    assert "after the LoRA was written" in text and "the LoRA stays" in text
    assert "JSON" in text


def test_the_errors_say_what_to_do(raw: str) -> None:
    text = paragraph(raw, "Errors you may meet")
    for hint in ("remap one first", "different LoRAs", "--keep", ".json", "--metadata minimal"):
        assert hint in text


def test_there_are_examples(raw: str) -> None:
    assert raw.count("anima-merger compat-fix") >= 4


def test_the_exit_codes_each_say_their_meaning(raw: str) -> None:
    assert "no error was found" in exit_line(raw, "0")
    assert "nothing to correct" in exit_line(raw, "1") and "JSON" in exit_line(raw, "1")
    assert "--keep" in exit_line(raw, "2")
    assert "unfinished file is removed" in exit_line(raw, "130")
    assert "closed it early" in exit_line(raw, "141")
