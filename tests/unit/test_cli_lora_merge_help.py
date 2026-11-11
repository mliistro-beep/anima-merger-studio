"""The help of `lora-merge` explains every option and labels each claim."""

import pytest

from anima_merger import cli
from tests.unit.test_cli_help import block, exit_line, paragraph

OPTIONS = (
    "--lora", "--strength", "--weights", "--source-blocks", "--mode", "--rank", "--no-te",
    "--metadata", "--format", "--precision", "--no-hash", "--check", "--out",
)  # fmt: skip


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["lora-merge", "--help"]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("option", OPTIONS)
def test_every_option_is_in_the_usage_and_explained(raw: str, option: str) -> None:
    assert raw.count(option) >= 2


def test_the_command_is_in_the_list_of_commands(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--help"]) == 0
    out = capsys.readouterr().out
    assert "lora-merge" in out and "merge several LoRAs into one LoRA" in out


def test_the_strengths_paragraph_explains_the_sums_with_their_labels(raw: str) -> None:
    text = paragraph(raw, "Strengths.")
    assert "1 + 1 is like loading both LoRAs at full strength" in text
    assert "halves most of what each LoRA has of its own" in text
    assert "almost unrelated (nearly orthogonal) directions" in text
    assert "probabile" in text and "0.4 + 0.4 gave good results" in text


def test_the_modes_say_what_is_lost_and_how_sure_it_is(raw: str) -> None:
    text = block(raw, "  concat ")
    assert "Nothing is lost" in text and "certo" in text and "da verificare su Anima" in text
    svd = block(raw, "  svd ")
    assert "energy kept" in svd and "5 modules" in svd and "90%" in svd
    assert "bf16 or fp16 adds its own loss" in svd
    assert "--rank without --mode svd is refused" in paragraph(raw, "Mode (--mode")


def test_generations_text_encoder_and_metadata_are_explained(raw: str) -> None:
    assert "moved in memory" in paragraph(raw, "Different generations.")
    te = paragraph(raw, "Text encoder (--no-te).")
    assert "da verificare su Anima" in te and "PEFT" in te and "--no-te or choose kohya" in te
    for mode in ("merged", "minimal", "first", "all"):
        assert block(raw, f"  {mode} ")
    assert "There is no fp8" in paragraph(raw, "Format (--format")


def test_the_errors_the_user_can_meet_say_what_to_do(raw: str) -> None:
    text = paragraph(raw, "Errors you may meet")
    for hint in (
        "--mode svd",
        "different models",
        "above 0",
        "--no-te or kohya",
        "merged or minimal",
    ):
        assert hint in text


def test_there_are_two_examples(raw: str) -> None:
    assert raw.count("anima-merger lora-merge --out") == 2


def test_the_exit_codes_each_say_their_meaning(raw: str) -> None:
    assert "no error was found" in exit_line(raw, "0")
    assert "nothing" in exit_line(raw, "1")
    assert "--rank without --mode svd" in exit_line(raw, "2")
    assert "unfinished file is removed" in exit_line(raw, "130")
    assert "closed it early" in exit_line(raw, "141")
