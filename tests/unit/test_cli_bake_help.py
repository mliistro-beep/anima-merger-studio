"""The help of `bake` explains every option, gives two examples and the honest limits."""

import pytest

from anima_merger import cli
from tests.unit.test_cli_help import block, exit_line, paragraph

OPTIONS = (
    "--lora", "--strength", "--weights", "--source-blocks", "--precision", "--keep-prefix",
    "--no-hash", "--te-dir", "--check", "--out",
)  # fmt: skip


@pytest.fixture
def raw(capsys: pytest.CaptureFixture[str]) -> str:
    assert cli.main(["bake", "--help"]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("option", OPTIONS)
def test_every_option_is_in_the_usage_and_explained(raw: str, option: str) -> None:
    assert raw.count(option) >= 2


def test_the_per_lora_options_say_they_belong_to_the_lora_before_them(raw: str) -> None:
    text = paragraph(raw, "Options of one LoRA.")
    assert "apply to the most recent --lora" in text and "exit code 2" in text
    assert "a negative number subtracts it" in block(raw, "  --strength S")
    assert "exactly like 'merge --weights'" in block(raw, "  --weights TEXT")
    assert "a guess" in block(raw, "  --source-blocks N")


def test_there_are_two_examples_one_lora_and_two_with_their_own_options(raw: str) -> None:
    assert "One LoRA at full strength:" in raw
    assert raw.count("anima-merger bake anima.safetensors") == 2
    assert "--strength 0.8 --weights" in raw and "--strength 0.6" in raw


def test_the_limits_are_stated_honestly(raw: str) -> None:
    text = paragraph(raw, "A baked model is close to")
    assert "not bit-identical" in text
    assert "same rounding ComfyUI and Krita do" in paragraph(raw, "Precision (--precision")


def test_the_text_encoder_paragraph_explains_the_option(raw: str) -> None:
    text = paragraph(raw, "Text encoder (--te-dir DIR).")
    assert "NAME" not in text and "-te.safetensors" in text
    assert "strength is NOT applied" in text and "removed again" in text
    assert "stops after the checkpoint was published" in text.replace(
        "If it stops after", "stops after"
    )
    assert "refused before anything is written" in text


def test_the_exit_codes_each_say_their_meaning(raw: str) -> None:
    assert "no error was found" in exit_line(raw, "0")
    assert "nothing" in exit_line(raw, "1")
    assert "before the first --lora" in exit_line(raw, "2")
    assert "unfinished files are removed" in exit_line(raw, "130")
    assert "closed it early" in exit_line(raw, "141")


def test_the_disk_space_paragraph_says_what_the_estimate_covers(raw: str) -> None:
    text = paragraph(raw, "Disk space.")
    assert "text encoder files" in text and "--te-dir" in text
    assert "Before any hashing or writing" in text and "does not count the file headers" in text
