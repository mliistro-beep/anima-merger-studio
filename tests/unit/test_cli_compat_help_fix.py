"""The help of `compat` describes the conflict fix suggestion."""

import pytest

from anima_merger import cli
from anima_merger.core.compat_verdict import FIX_MAX_COSINE
from tests.unit.test_cli_help import paragraph


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["compat", "--help"]) == 0
    return capsys.readouterr().out


def test_the_help_has_a_paragraph_for_the_conflict_fix(raw: str) -> None:
    text = paragraph(raw, "The conflict fix.")
    assert "anima-merger compat-fix --keep" in text and "--fix" in text
    assert "writes a new LoRA" in text and "real --out name" in text and "NEW.safetensors" in text


def test_the_paragraph_says_which_lora_is_fixed_and_how_to_swap(raw: str) -> None:
    text = paragraph(raw, "The conflict fix.")
    assert "always proposes to fix the second LoRA of the pair" in text
    assert "swap --keep and --fix" in text


def test_the_paragraph_says_strengths_and_weights_are_not_carried(raw: str) -> None:
    text = paragraph(raw, "The conflict fix.")
    assert "strengths and block weights you gave to compat are not carried" in text
    assert "--source-blocks" in text


def test_the_paragraph_says_when_it_is_not_offered(raw: str) -> None:
    text = paragraph(raw, "The conflict fix.")
    assert "different generations" in text
    assert f"total cosine above {FIX_MAX_COSINE}" in text


def test_the_paragraph_labels_the_improvement_of_the_images(raw: str) -> None:
    text = paragraph(raw, "The conflict fix.")
    assert "da verificare su Anima" in text
