"""What the Preview page checks before Check and Start, and the notes it shows."""

from pathlib import Path

import pytest

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.model_summary import FileFacts
from anima_merger.viewmodel.preview_form import PreviewForm
from anima_merger.viewmodel.preview_validation import (
    prompt_notes,
    text_encoder_note,
    validate_form,
)


@pytest.fixture
def files(tmp_path: Path) -> tuple[str, str]:
    checkpoint = tmp_path / "anima.safetensors"
    lora = tmp_path / "style.safetensors"
    checkpoint.write_bytes(b"x")
    lora.write_bytes(b"x")
    return str(checkpoint), str(lora)


def fields(form: PreviewForm, *counts: int | None, checkpoint: int | None = 28) -> list[str]:
    return [problem.field for problem in validate_form(form, checkpoint, counts)]


def test_a_complete_form_has_no_problem(files: tuple[str, str], tmp_path: Path) -> None:
    checkpoint, lora = files
    form = PreviewForm(
        checkpoint=checkpoint,
        prompt="1girl",
        loras=(BakeLoraRow(path=lora, strength="0.8"),),
        out=str(tmp_path / "new.png"),
    )

    assert validate_form(form, 28, (28,)) == ()


def test_the_checkpoint_must_be_chosen_and_read(files: tuple[str, str]) -> None:
    checkpoint, _ = files

    assert fields(PreviewForm(prompt="x")) == ["checkpoint"]
    assert fields(PreviewForm(checkpoint=checkpoint, prompt="x"), checkpoint=None) == ["checkpoint"]


def test_the_prompt_must_say_something_and_fit(files: tuple[str, str]) -> None:
    checkpoint, _ = files

    assert fields(PreviewForm(checkpoint=checkpoint)) == ["prompt"]
    assert fields(PreviewForm(checkpoint=checkpoint, prompt="x" * 4001)) == ["prompt"]
    assert fields(PreviewForm(checkpoint=checkpoint, prompt="x", negative="y" * 4001)) == [
        "negative"
    ]


def test_a_template_alone_is_a_prompt(files: tuple[str, str]) -> None:
    checkpoint, _ = files

    assert fields(PreviewForm(checkpoint=checkpoint, prompt_template="masterpiece")) == []


def test_the_rows_need_a_file_a_strength_and_a_generation_that_fits(
    files: tuple[str, str],
) -> None:
    checkpoint, lora = files
    rows = (
        BakeLoraRow(),
        BakeLoraRow(path=lora, strength="much"),
        BakeLoraRow(path=lora),
    )
    form = PreviewForm(checkpoint=checkpoint, prompt="x", loras=rows)

    assert fields(form, None, 28, 40) == ["lora-0", "lora-1-strength", "lora-2"]


def test_too_many_rows_are_one_problem(files: tuple[str, str]) -> None:
    checkpoint, lora = files
    form = PreviewForm(checkpoint=checkpoint, prompt="x", loras=(BakeLoraRow(path=lora),) * 9)

    assert fields(form, *([28] * 9)) == ["loras"]


def test_the_values_are_checked(files: tuple[str, str]) -> None:
    checkpoint, _ = files
    form = PreviewForm(
        checkpoint=checkpoint,
        prompt="x",
        size_format="custom",
        width="100",
        height="99999",
        steps="0",
        cfg="x",
        seed="-1",
        sampler="dpm",
        flow_shift="0",
    )

    assert fields(form) == [
        "width",
        "height",
        "steps",
        "cfg",
        "seed",
        "sampler",
        "flow-shift",
    ]


def test_the_image_file_must_be_new_and_a_png(files: tuple[str, str], tmp_path: Path) -> None:
    checkpoint, _ = files
    taken = tmp_path / "taken.png"
    taken.write_bytes(b"x")

    for out in (str(taken), str(tmp_path / "x.jpg"), str(tmp_path / "missing" / "x.png")):
        assert fields(PreviewForm(checkpoint=checkpoint, prompt="x", out=out)) == ["out"]


def test_a_long_prompt_gets_a_note_about_the_text_encoder_limit() -> None:
    assert prompt_notes(PreviewForm(prompt="1girl")) == ()
    (note,) = prompt_notes(PreviewForm(prompt="word " * 500))
    assert "512" in note


def test_a_lora_with_a_text_encoder_part_gets_a_note() -> None:
    plain = FileFacts(True, 28)
    with_te = FileFacts(True, 28, has_text_encoder=True)

    assert text_encoder_note(None) == ""
    assert text_encoder_note(plain) == ""
    assert "text encoder" in text_encoder_note(with_te)


def test_without_the_checkpoint_it_is_neither_asked_nor_compared() -> None:
    form = PreviewForm(prompt="x", loras=(BakeLoraRow("/l/a.safetensors"),))

    problems = validate_form(form, 28, (40,), with_checkpoint=False)

    assert not [p for p in problems if p.field == "checkpoint" or "blocks" in p.text]
