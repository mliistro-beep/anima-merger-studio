"""The help of `lora-resize` explains every option and labels each claim."""

import pytest

from anima_merger import cli
from anima_merger.core.lora_format import MAX_LORA_RANK
from tests.unit.test_cli_help import block, exit_line, paragraph

OPTIONS = (
    "--out", "--rank", "--rank-method", "--rank-param", "--source-blocks", "--no-te",
    "--metadata", "--format", "--precision", "--no-hash", "--check", "--csv",
)  # fmt: skip


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["lora-resize", "--help"]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("option", OPTIONS)
def test_every_option_is_in_the_usage_and_explained(raw: str, option: str) -> None:
    assert raw.count(option) >= 2


def test_the_command_is_in_the_list_of_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "lora-resize" in out and "lower the rank of a LoRA" in out


def test_the_introduction_says_the_rank_is_a_maximum_and_the_best_approximation(
    raw: str,
) -> None:
    text = paragraph(raw, "Make a LoRA smaller")
    assert "maximum" in text and "never goes above its own rank" in text
    assert "best approximation" in text and "certo" in text


@pytest.mark.parametrize("method", ["fixed", "sv_ratio", "sv_cumulative", "sv_fro", "sv_knee"])
def test_every_rule_has_its_own_block(raw: str, method: str) -> None:
    assert block(raw, f"  {method} ")


def test_the_rules_say_what_they_do_and_how_sure_it_is(raw: str) -> None:
    assert "an empty module stays at that rank" in block(raw, "  fixed ")
    fro = block(raw, "  sv_fro ")
    assert "90.25%" in fro and "kohya" in fro and "0.9-0.95" in fro and "probabile" in fro
    knee = block(raw, "  sv_knee ")
    assert "knee" in knee and "heuristic" in knee and "probabile" in knee
    assert "gives 1" in knee and "rank 1" in knee
    assert "singular value" in block(raw, "  sv_ratio ")
    assert "sum" in block(raw, "  sv_cumulative ")


def test_the_rank_paragraph_gives_the_limit_of_a_rank(raw: str) -> None:
    assert f"1 to {MAX_LORA_RANK}" in paragraph(raw, "Rank (--rank")


def test_the_rank_paragraph_explains_the_default_maximum(raw: str) -> None:
    text = paragraph(raw, "Rank (--rank")
    assert "fixed" in text and "without --rank" in text and "largest rank" in text


def test_the_energy_paragraph_is_labelled(raw: str) -> None:
    text = paragraph(raw, "Energy kept.")
    assert "90%" in text and "certo" in text and "da verificare su Anima" in text
    assert "5 modules" in text


def test_the_example_is_labelled_probabile(raw: str) -> None:
    text = paragraph(raw, "An example")
    assert "rank 32" in text and "88%" in text and "91%" in text and "probabile" in text
    assert "full rank" in paragraph(raw, "Full rank.") and "certo" in paragraph(raw, "Full rank.")


def test_check_and_csv_are_explained(raw: str) -> None:
    check = paragraph(raw, "Check (--check).")
    assert "reads the factors" in check
    assert "the time grows with the size of the file" in check and "a few seconds" not in check
    assert "creates nothing" in check
    csv = paragraph(raw, "CSV (--csv")
    for column in ("module", "part", "old_rank", "new_rank", "energy_kept"):
        assert column in csv
    assert "0 to 1" in csv and "new file" in csv and ".csv" in csv
    assert "6 significant digits" in csv


def test_metadata_format_precision_and_text_encoder_are_explained(raw: str) -> None:
    for mode in ("first", "merged", "minimal", "all"):
        assert block(raw, f"  {mode} ")
    first = block(raw, "  first ")
    assert "copied as it is" in first and "without the hashes, ss_network_args" in first
    assert "written again if every module ends with the same rank" in first
    merged = block(raw, "  merged ")
    assert "not a copy" in merged and "plain text" in merged and "tag frequencies" in merged
    assert "rank and alpha when" in merged and "base model version" in merged
    assert "without the tags" in block(raw, "  minimal ")
    every = block(raw, "  all ")
    assert "under the prefix lora1." in every and "plus the recipe" in every
    safest = paragraph(raw, "Metadata (--metadata")
    assert "merged is the safest choice" in safest and "copies no free text" in safest
    assert "There is no fp8" in paragraph(raw, "Format (--format")
    te = paragraph(raw, "Text encoder (--no-te).")
    assert "same rule" in te and "da verificare su Anima" in te and "PEFT" in te
    assert "Disk space" in raw and "Hash (--no-hash)" in raw


def test_the_errors_say_what_to_do(raw: str) -> None:
    text = paragraph(raw, "Errors you may meet")
    for hint in ("--rank-param", "--no-te", "already exists", ".csv"):
        assert hint in text


def test_there_are_examples(raw: str) -> None:
    assert raw.count("anima-merger lora-resize") >= 3


def test_the_exit_codes_each_say_their_meaning(raw: str) -> None:
    assert "no error was found" in exit_line(raw, "0")
    assert "nothing" in exit_line(raw, "1") and "CSV" in exit_line(raw, "1")
    assert "--rank-param" in exit_line(raw, "2")
    assert "unfinished file is removed" in exit_line(raw, "130")
    assert "closed it early" in exit_line(raw, "141")


def test_lora_merge_help_points_to_the_rules_of_lora_resize(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["lora-merge", "--help"]) == 0
    raw = capsys.readouterr().out
    text = paragraph(raw, "Rank rules (--rank-method")
    assert "lora-resize --help" in text and "maximum" in text and "--mode svd" in text
    assert "--check does not read the factors" in text and "largest possible" in text
    assert raw.count("--rank-method") >= 2 and raw.count("--rank-param") >= 2
