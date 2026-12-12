"""What the Bake page says before it runs: plain messages with what to do."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.source_limits import MAX_BAKE_LORAS
from anima_merger.viewmodel.bake_form import BakeForm, BakeLoraRow
from anima_merger.viewmodel.bake_validation import duplicate_notes, validate_form
from anima_merger.viewmodel.merge_validation import FormProblem


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    made = {}
    for name in ("ckpt", "one", "two"):
        path = tmp_path / f"{name}.safetensors"
        path.write_bytes(b"x")
        made[name] = path
    return made


@pytest.fixture
def good(files: dict[str, Path], tmp_path: Path) -> BakeForm:
    return BakeForm(
        checkpoint=str(files["ckpt"]),
        loras=(BakeLoraRow(str(files["one"])),),
        out=str(tmp_path / "out.safetensors"),
    )


def fields(problems: tuple[FormProblem, ...]) -> list[str]:
    return [problem.field for problem in problems]


def text_of(problems: tuple[FormProblem, ...], field: str) -> str:
    return next(problem.text for problem in problems if problem.field == field)


def test_a_good_form_has_no_problem(good: BakeForm) -> None:
    assert validate_form(good, 28, (28,)) == ()


def test_an_empty_form_asks_for_the_checkpoint_a_lora_and_the_output() -> None:
    problems = validate_form(BakeForm(), None, ())

    assert fields(problems) == ["checkpoint", "loras", "out"]
    assert "Choose the checkpoint" in text_of(problems, "checkpoint")
    assert "Add at least one LoRA" in text_of(problems, "loras")
    assert "Choose where" in text_of(problems, "out")


def test_a_row_without_a_file_names_its_number(good: BakeForm) -> None:
    form = replace(good, loras=(*good.loras, BakeLoraRow()))

    problems = validate_form(form, 28, (28, None))

    assert fields(problems) == ["lora-1"]
    assert "LoRA 2" in problems[0].text and "remove the row" in problems[0].text


@pytest.mark.parametrize("name", ["x.ckpt", "x.txt", "missing.safetensors"])
def test_a_checkpoint_path_that_is_no_model_file_says_what_to_choose(
    good: BakeForm, tmp_path: Path, name: str
) -> None:
    problems = validate_form(replace(good, checkpoint=str(tmp_path / name)), None, (28,))

    assert fields(problems) == ["checkpoint"]
    assert problems[0].text.startswith("Checkpoint: ")


def test_a_checkpoint_not_read_yet_or_not_usable_is_a_problem_of_its_own(good: BakeForm) -> None:
    problems = validate_form(good, None, (28,))

    assert fields(problems) == ["checkpoint"]
    assert (
        "cannot be used yet" in problems[0].text and "message under the field" in problems[0].text
    )


def test_a_lora_path_that_is_no_model_file_or_not_usable_is_told(
    good: BakeForm, tmp_path: Path
) -> None:
    form = replace(good, loras=(BakeLoraRow(str(tmp_path / "gone.safetensors")), good.loras[0]))

    problems = validate_form(form, 28, (None, None))

    assert fields(problems) == ["lora-0", "lora-1"]
    assert "LoRA 1: " in problems[0].text and "does not exist" in problems[0].text
    assert "LoRA 2 cannot be used yet" in problems[1].text


def test_more_loras_than_a_bake_takes_are_refused_with_the_way_out(
    good: BakeForm, files: dict[str, Path]
) -> None:
    rows = tuple(BakeLoraRow(str(files["one"])) for _ in range(MAX_BAKE_LORAS + 1))

    problems = validate_form(replace(good, loras=rows), 28, (28,) * len(rows))

    assert fields(problems) == ["loras"]
    assert str(MAX_BAKE_LORAS) in problems[0].text and "two steps" in problems[0].text


def test_a_lora_for_more_blocks_than_the_checkpoint_is_refused(good: BakeForm) -> None:
    problems = validate_form(good, 28, (40,))

    assert fields(problems) == ["lora-0"]
    assert "at least 40 blocks" in problems[0].text and "28" in problems[0].text


def test_an_explicit_generation_smaller_than_the_blocks_found_is_refused(good: BakeForm) -> None:
    form = replace(good, loras=(replace(good.loras[0], source_blocks="28"),))

    problems = validate_form(form, 52, (40,))

    assert fields(problems) == ["lora-0-source-blocks"]
    assert "at least 40 blocks" in problems[0].text and "or Automatic" in problems[0].text


@pytest.mark.parametrize(("chosen", "checkpoint"), [("40", 40), ("40", 52), ("52", 52)])
def test_a_generation_equal_or_larger_than_the_blocks_found_is_fine(
    good: BakeForm, chosen: str, checkpoint: int
) -> None:
    form = replace(good, loras=(replace(good.loras[0], source_blocks=chosen),))

    assert validate_form(form, checkpoint, (40,)) == ()


def test_a_generation_larger_than_the_checkpoint_is_refused(good: BakeForm) -> None:
    form = replace(good, loras=(replace(good.loras[0], source_blocks="40"),))

    problems = validate_form(form, 28, (28,))

    assert fields(problems) == ["lora-0-source-blocks"]
    assert "more blocks than the checkpoint" in problems[0].text


def test_a_generation_that_is_not_one_is_told(good: BakeForm) -> None:
    form = replace(good, loras=(replace(good.loras[0], source_blocks="30"),))

    problems = validate_form(form, 28, (28,))

    assert fields(problems) == ["lora-0-source-blocks"] and "28, 40 or 52" in problems[0].text


@pytest.mark.parametrize("text", ["0,8", "abc", "nan"])
def test_a_strength_that_is_not_a_number_is_told(good: BakeForm, text: str) -> None:
    form = replace(good, loras=(replace(good.loras[0], strength=text),))

    problems = validate_form(form, 28, (28,))

    assert fields(problems) == ["lora-0-strength"] and "point" in problems[0].text


def test_a_negative_and_a_tiny_strength_are_fine(good: BakeForm) -> None:
    rows = (replace(good.loras[0], strength="-0.5"), replace(good.loras[0], strength="1e-05"))

    assert validate_form(replace(good, loras=rows), 28, (28, 28)) == ()


def test_weights_are_checked_for_the_layout_of_the_checkpoint(good: BakeForm) -> None:
    row = replace(good.loras[0], weights="blocks.30=0.5")

    assert fields(validate_form(replace(good, loras=(row,)), 28, (28,))) == ["lora-0-weights"]
    assert validate_form(replace(good, loras=(row,)), 40, (28,)) == ()
    text = text_of(validate_form(replace(good, loras=(row,)), 28, (28,)), "lora-0-weights")
    assert text.startswith("LoRA 1, weights: ")


def test_weights_wait_for_a_checkpoint_whose_layout_is_known(good: BakeForm) -> None:
    row = replace(good.loras[0], weights="blocks.30=0.5")

    problems = validate_form(replace(good, loras=(row,)), None, (28,))

    assert fields(problems) == ["checkpoint"]


def test_the_text_encoder_folder_must_exist(good: BakeForm, tmp_path: Path) -> None:
    assert validate_form(replace(good, te_dir=str(tmp_path)), 28, (28,)) == ()
    for bad in (str(tmp_path / "nope"), str(tmp_path / "ckpt.safetensors")):
        problems = validate_form(replace(good, te_dir=bad), 28, (28,))
        assert fields(problems) == ["te-dir"] and "folder" in problems[0].text


def test_an_existing_output_or_a_source_as_output_is_refused(
    good: BakeForm, files: dict[str, Path]
) -> None:
    files["one"].with_name("taken.safetensors").write_bytes(b"x")
    taken = replace(good, out=str(files["one"].with_name("taken.safetensors")))
    same = replace(good, out=str(files["one"]))
    wrong_name = replace(good, out=str(files["one"].with_name("x.bin")))

    for form in (taken, same, wrong_name):
        problems = validate_form(form, 28, (28,))
        assert fields(problems) == ["out"]
        assert problems[0].text.startswith("The output file cannot be used. ")


def test_the_checkpoint_as_output_is_refused(good: BakeForm) -> None:
    problems = validate_form(replace(good, out=good.checkpoint), 28, (28,))

    assert fields(problems) == ["out"]


def test_an_unknown_precision_is_told(good: BakeForm) -> None:
    problems = validate_form(replace(good, precision="int4"), 28, (28,))

    assert fields(problems) == ["precision"] and "Choose one" in problems[0].text


def test_the_problems_come_in_the_order_of_the_page(good: BakeForm) -> None:
    form = BakeForm(loras=(BakeLoraRow(),), te_dir="/nope/x", precision="no", out="")

    assert fields(validate_form(form, None, (None,))) == [
        "checkpoint",
        "lora-0",
        "te-dir",
        "out",
        "precision",
    ]


def test_the_same_file_twice_is_a_note_not_a_problem(good: BakeForm) -> None:
    other = BakeLoraRow(good.loras[0].path + "x")
    form = replace(good, loras=(good.loras[0], other, good.loras[0], good.loras[0]))

    notes = duplicate_notes(form)

    assert validate_form(form, 28, (28, 28, 28, 28)) != ()  # only the missing file of row 2
    assert len(notes) == 1
    assert "LoRA 1, LoRA 3 and LoRA 4" in notes[0] and "warn" in notes[0]
    assert duplicate_notes(replace(form, loras=(good.loras[0], other))) == ()
    assert duplicate_notes(replace(form, loras=(BakeLoraRow(), BakeLoraRow()))) == ()
