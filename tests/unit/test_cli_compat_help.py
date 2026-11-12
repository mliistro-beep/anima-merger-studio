"""The help of `compat` explains every option, each measure and each light, and labels claims."""

import pytest

from anima_merger import cli, cli_compat_help
from anima_merger.core.compat_verdict import (
    COSINE_RED_ABOVE,
    COSINE_YELLOW_FROM,
    OVERLAP_RED_ABOVE,
    OVERLAP_YELLOW_FROM,
    STRENGTH_RED_ABOVE,
    STRENGTH_YELLOW_FROM,
)
from tests.unit.test_cli_help import block, exit_line, paragraph

OPTIONS = (
    "--lora", "--strength", "--weights", "--source-blocks", "--base", "--all-pairs", "--json",
    "--csv",
)  # fmt: skip


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["compat", "--help"]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("option", OPTIONS)
def test_every_option_is_in_the_usage_and_explained(raw: str, option: str) -> None:
    assert raw.count(option) >= 2


def test_the_command_is_in_the_list_of_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "compat" in out and "2 to 8 LoRAs" in out


def test_the_intro_says_what_the_command_answers_and_what_it_does_not_do(raw: str) -> None:
    text = paragraph(raw, "Check what happens")
    assert "2 to 8 LoRAs" in text and "weights alone" in text
    assert "Krita or ComfyUI" in text and "without generating an image" in text
    assert "only read" in text or "never written" in text


def test_every_measure_says_what_it_shows_and_the_typical_effect_on_the_images(raw: str) -> None:
    cosine = block(raw, "  cosine ")
    assert "same direction" in cosine and "opposite" in cosine
    assert "burnt" in cosine and "cancel" in cosine and "certo" in cosine
    overlap = block(raw, "  overlap ")
    assert "chance" in overlap and "dominate" in overlap and "above chance" in overlap
    strength = block(raw, "  strength ")
    assert "strongest" in strength and "spoil" in strength


def test_the_thresholds_of_the_lights_are_the_real_ones_and_to_verify(raw: str) -> None:
    text = paragraph(raw, "The lights.")
    for value in (
        COSINE_YELLOW_FROM, COSINE_RED_ABOVE, OVERLAP_YELLOW_FROM, OVERLAP_RED_ABOVE,
        STRENGTH_YELLOW_FROM, STRENGTH_RED_ABOVE,
    ):  # fmt: skip
        assert f"{value:g}" in text
    assert "da verificare su Anima" in text and "first calibration" in text
    assert "small share" in text and "sqrt(N / 2)" in text
    assert "does not mean" in text


def test_the_real_examples_are_labelled_probable(raw: str) -> None:
    text = paragraph(raw, "Real examples")
    assert "probabile" in text
    assert "0.08" in text and "green" in text and "same subject" in text
    assert "0.97" in text and "red" in text and "two epochs of the same LoRA" in text


def test_the_suggestions_are_explained_with_where_to_use_them(raw: str) -> None:
    text = paragraph(raw, "Using the suggestions.")
    assert "--strength" in text and "Krita" in text and "ComfyUI" in text
    assert "--weights" in text and "lora-merge" in text and "bake" in text
    assert "probabile" in text and "da verificare su Anima" in text
    assert "test image" in text


def test_the_base_and_its_limit_are_explained(raw: str) -> None:
    text = paragraph(raw, "Base checkpoint (--base).")
    assert "touch" in text and "not the whole checkpoint" in text
    assert "no light" in text and "about 20 seconds" in text
    assert "same generation" in text or "same number of blocks" in text


def test_all_pairs_json_and_csv_are_explained(raw: str) -> None:
    assert "worst pair" in paragraph(raw, "Blocks (--all-pairs).")
    files = paragraph(raw, "Files (--json, --csv).")
    assert "schema_version 1" in files and "no folder name" in files
    assert "one row per pair and scope" in files and "never overwritten" in files
    assert "before any work" in files


def test_different_generations_and_block_weights_are_explained(raw: str) -> None:
    text = paragraph(raw, "Different generations.")
    assert "moved in memory" in text and "lora-merge" in text
    assert "weights must be written" in text


def test_the_errors_the_user_can_meet_say_what_to_do(raw: str) -> None:
    text = paragraph(raw, "Errors you may meet")
    for hint in ("different model sizes", "smaller groups", "--base", "safetensors"):
        assert hint in text


def test_there_are_examples(raw: str) -> None:
    assert raw.count("anima-merger compat --lora") >= 2


def test_the_exit_codes_each_say_their_meaning(raw: str) -> None:
    assert "any light" in exit_line(raw, "0") and "result" in exit_line(raw, "0")
    assert "different model sizes" in exit_line(raw, "1")
    assert "fewer than 2" in exit_line(raw, "2") and "more than 8" in exit_line(raw, "2")
    assert "nothing is written" in exit_line(raw, "130")
    assert "closed it early" in exit_line(raw, "141")


def test_every_text_that_names_the_limit_is_built_from_the_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cli_compat_help, "COMPAT_LORA_LIMIT", 7, raising=False)
    description = cli_compat_help.compat_description()
    assert "2 to 7 LoRAs" in description and "more than 7:" in description
    assert "8" not in description.split("Errors you may meet")[1].split("Examples.")[0]
    assert "more than 7" in cli_compat_help.compat_exit_codes()
    assert "more than 8" not in cli_compat_help.compat_exit_codes()


def test_the_real_help_names_the_real_limit(raw: str) -> None:
    from anima_merger.cli_lora_groups import COMPAT_LORA_LIMIT

    assert f"2 to {COMPAT_LORA_LIMIT} LoRAs" in raw
    assert f"more than {COMPAT_LORA_LIMIT}" in exit_line(raw, "2")


def test_the_base_time_is_given_with_the_conditions_it_was_measured_in(raw: str) -> None:
    text = paragraph(raw, "Base checkpoint (--base).")
    assert "about 20 seconds measured on a fast disk with the file in cache" in text
    assert "longer on a slow or cold disk (probabile)" in text


def test_the_block_weights_are_said_to_be_written_for_the_generation_of_the_check(raw: str) -> None:
    text = paragraph(raw, "Using the suggestions.")
    assert "applies after that LoRA's --lora in lora-merge" in text
    assert "or in bake when the checkpoint has N blocks" in text
    assert "written for the generation the LoRAs end in" in text
