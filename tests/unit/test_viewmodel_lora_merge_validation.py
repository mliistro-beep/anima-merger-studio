"""What the Merge LoRA page says before it runs: plain messages with what to do."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.lora_merge_form import MAX_LORAS, LoraMergeForm
from anima_merger.viewmodel.lora_merge_validation import (
    duplicate_notes,
    generation_notes,
    validate_form,
)
from anima_merger.viewmodel.model_summary import FileFacts


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    made = {}
    for name in ("one", "two", "three"):
        path = tmp_path / f"{name}.safetensors"
        path.write_bytes(b"x")
        made[name] = path
    return made


@pytest.fixture
def good(files: dict[str, Path], tmp_path: Path) -> LoraMergeForm:
    return LoraMergeForm(
        loras=(BakeLoraRow(str(files["one"])), BakeLoraRow(str(files["two"]))),
        out=str(tmp_path / "out.safetensors"),
    )


def facts(count: int | None, *, stamp: int | None = None, te: bool = False) -> FileFacts:
    return FileFacts(True, count, lora_format="kohya", has_text_encoder=te, remap_stamp_to=stamp)


def fields(problems: tuple[FormProblem, ...]) -> list[str]:
    return [problem.field for problem in problems]


def text_of(problems: tuple[FormProblem, ...], field: str) -> str:
    return next(problem.text for problem in problems if problem.field == field)


def check(
    form: LoraMergeForm, counts: tuple[int | None, ...], found: tuple[FileFacts | None, ...] = ()
) -> tuple[FormProblem, ...]:
    return validate_form(form, counts, found or tuple(facts(count) for count in counts))


def test_a_good_form_has_no_problem(good: LoraMergeForm) -> None:
    assert check(good, (28, 28)) == ()


def test_one_lora_is_enough_as_for_the_command(good: LoraMergeForm) -> None:
    assert check(replace(good, loras=good.loras[:1]), (28,)) == ()


def test_an_empty_form_asks_for_a_lora_and_the_output() -> None:
    problems = validate_form(LoraMergeForm(), (), ())

    assert fields(problems) == ["loras", "out"]
    assert "Add at least one LoRA" in text_of(problems, "loras")
    assert "Choose where" in text_of(problems, "out")


def test_too_many_loras_are_told(good: LoraMergeForm) -> None:
    form = replace(good, loras=(BakeLoraRow("/a.safetensors"),) * (MAX_LORAS + 1))

    problems = check(form, (28,) * (MAX_LORAS + 1))

    assert fields(problems) == ["loras"]
    assert f"at most {MAX_LORAS}" in problems[0].text and "two steps" in problems[0].text


def test_a_row_without_a_file_or_not_read_yet_names_its_number(good: LoraMergeForm) -> None:
    form = replace(good, loras=(*good.loras, BakeLoraRow()))

    problems = check(form, (28, None, None))

    assert fields(problems) == ["lora-1", "lora-2"]
    assert "LoRA 2 cannot be used yet" in problems[0].text
    assert "LoRA 3" in problems[1].text and "remove the row" in problems[1].text


def test_a_missing_file_is_told_with_the_number(good: LoraMergeForm, tmp_path: Path) -> None:
    form = replace(good, loras=(BakeLoraRow(str(tmp_path / "gone.safetensors")),))

    problems = check(form, (None,))

    assert fields(problems) == ["lora-0"] and problems[0].text.startswith("LoRA 1: ")


def test_a_bad_strength_is_told(good: LoraMergeForm, files: dict[str, Path]) -> None:
    form = replace(good, loras=(BakeLoraRow(str(files["one"]), strength="0,5"),))

    problems = check(form, (28,))

    assert fields(problems) == ["lora-0-strength"] and "written with a point" in problems[0].text


def test_a_generation_below_the_blocks_of_the_file_is_told(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    form = replace(good, loras=(BakeLoraRow(str(files["one"]), source_blocks="28"),))

    problems = check(form, (40,))

    assert fields(problems) == ["lora-0-source-blocks"]
    assert "Choose 40 or more, or Automatic" in problems[0].text


def test_a_generation_that_is_not_one_is_told(good: LoraMergeForm, files: dict[str, Path]) -> None:
    form = replace(good, loras=(BakeLoraRow(str(files["one"]), source_blocks="30"),))

    assert fields(check(form, (28,))) == ["lora-0-source-blocks"]


def test_weights_for_28_blocks_are_refused_when_another_lora_makes_the_merge_52(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    rows = (
        BakeLoraRow(str(files["one"]), weights="blocks.40=0.5"),
        BakeLoraRow(str(files["two"]), weights="blocks.0-3=0.5"),
    )
    form = replace(good, loras=rows)

    # LoRA 1 is made for 28, LoRA 2 for 52: the merge has 52 blocks, so block 40 is fine
    assert check(form, (28, 52)) == ()


def test_weights_that_fit_only_the_own_generation_name_the_deciding_lora(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    # a plain list holds one value per slider: 32 for 28 blocks, 56 for 52
    own = ",".join(["1"] * 32)
    form = replace(good, loras=(BakeLoraRow(str(files["one"]), weights=own), good.loras[1]))

    problems = check(form, (28, 52))

    assert fields(problems) == ["lora-0-weights"]
    text = problems[0].text
    assert text.startswith("LoRA 1, weights: ")
    assert "ends in 52 blocks because of LoRA 2 ('two.safetensors')" in text
    assert "weights must be written for 52 blocks" in text


def test_weights_that_fit_no_generation_are_told_plainly(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    form = replace(good, loras=(BakeLoraRow(str(files["one"]), weights="blocks.99=0.5"),))

    problems = check(form, (28,))

    assert fields(problems) == ["lora-0-weights"]
    assert "ends in" not in problems[0].text and problems[0].text.startswith("LoRA 1, weights: ")


def test_weights_of_the_same_generation_are_checked_against_it(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    form = replace(good, loras=(BakeLoraRow(str(files["one"]), weights="blocks.30=0.5"),))

    assert fields(check(form, (28,))) == ["lora-0-weights"]
    assert check(form, (40,)) == ()  # 40 blocks: block 30 exists


def test_weights_wait_until_every_file_is_known(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    form = replace(
        good, loras=(BakeLoraRow(str(files["one"]), weights="blocks.99=0.5"), good.loras[1])
    )

    assert fields(check(form, (28, None))) == ["lora-1"]  # the weights are judged later


def test_a_stamp_makes_the_generation_the_weights_are_judged_for(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    form = replace(good, loras=(BakeLoraRow(str(files["one"]), weights="blocks.30=0.5"),))

    assert check(form, (28,), (facts(28, stamp=40),)) == ()


def test_the_svd_mode_asks_for_a_rank_and_its_rule(good: LoraMergeForm) -> None:
    svd = replace(good, mode="svd")

    assert fields(check(svd, (28, 28))) == ["rank"]
    assert "needs a rank" in text_of(check(svd, (28, 28)), "rank")
    assert fields(check(replace(svd, rank="0"), (28, 28))) == ["rank"]
    assert check(replace(svd, rank="16"), (28, 28)) == ()
    dynamic = replace(svd, rank="16", rank_method="sv_fro")
    assert fields(check(dynamic, (28, 28))) == ["rank-param"]
    assert fields(check(replace(dynamic, rank_param="1.5"), (28, 28))) == ["rank-param"]
    assert check(replace(dynamic, rank_param="0.9"), (28, 28)) == ()


def test_the_rank_is_not_asked_for_with_concat(good: LoraMergeForm) -> None:
    assert check(replace(good, rank="", rank_method="sv_fro", rank_param="x"), (28, 28)) == ()


def test_a_choice_that_is_not_one_of_the_list_is_told(good: LoraMergeForm) -> None:
    changes: list[tuple[str, dict[str, Any]]] = [
        ("mode", {"mode": "sum"}),
        ("metadata", {"metadata": "x"}),
        ("format", {"file_format": "loha"}),
        ("precision", {"precision": "fp8"}),
    ]
    for field, change in changes:
        assert fields(check(replace(good, **change), (28, 28))) == [field]


def test_peft_cannot_hold_a_text_encoder_part(good: LoraMergeForm) -> None:
    peft = replace(good, file_format="peft")
    found = (facts(28, te=True), facts(28))

    problems = check(peft, (28, 28), found)

    assert fields(problems) == ["format"]
    assert "these LoRAs have one: LoRA 1." in problems[0].text
    assert "kohya" in problems[0].text and "Leave the text encoder part out" in problems[0].text
    both = check(peft, (28, 28), (facts(28, te=True), facts(28, te=True)))
    assert "these LoRAs have one: LoRA 1 and LoRA 2." in both[0].text
    assert check(replace(peft, no_te=True), (28, 28), found) == ()
    assert check(replace(good, file_format="kohya"), (28, 28), found) == ()
    assert check(peft, (28, 28), (None, facts(28))) == ()


def test_an_output_that_exists_or_is_a_source_is_refused(
    good: LoraMergeForm, files: dict[str, Path], tmp_path: Path
) -> None:
    existing = tmp_path / "there.safetensors"
    existing.write_bytes(b"x")

    assert "already exists" in text_of(check(replace(good, out=str(existing)), (28, 28)), "out")
    assert fields(check(replace(good, out=str(files["one"])), (28, 28))) == ["out"]
    assert fields(check(replace(good, out=str(tmp_path / "x.bin")), (28, 28))) == ["out"]


def test_the_same_lora_twice_is_a_note_not_a_problem(good: LoraMergeForm) -> None:
    form = replace(good, loras=(good.loras[0], good.loras[0]))

    assert check(form, (28, 28)) == ()
    (note,) = duplicate_notes(form)
    assert "LoRA 1 and LoRA 2 are the same file" in note
    assert duplicate_notes(good) == ()


def test_loras_of_different_generations_are_told_where_the_merge_ends(good: LoraMergeForm) -> None:
    notes = generation_notes(good, (28, 52), (facts(28), facts(52)))

    (note,) = notes
    assert "merge ends in 52 blocks" in note and "LoRA 2" in note
    assert "written for 52 blocks" in note


def test_no_generation_note_for_one_generation_or_unknown_files(good: LoraMergeForm) -> None:
    assert generation_notes(good, (28, 28), (facts(28), facts(28))) == ()
    assert generation_notes(good, (28, None), (facts(28), None)) == ()
    assert generation_notes(good, (), ()) == ()


def test_weights_that_fit_neither_generation_do_not_blame_the_deciding_lora(
    good: LoraMergeForm, files: dict[str, Path]
) -> None:
    row = BakeLoraRow(str(files["one"]), weights="blocks.99=0.5")
    form = replace(good, loras=(row, good.loras[1]))

    problems = check(form, (28, 52))

    assert fields(problems) == ["lora-0-weights"] and "ends in" not in problems[0].text


def test_the_peft_rule_ignores_a_lora_whose_strength_is_zero(good: LoraMergeForm) -> None:
    peft = replace(good, file_format="peft")
    found = (facts(28, te=True), facts(28))
    zero = replace(peft, loras=(replace(good.loras[0], strength="0"), good.loras[1]))
    negative = replace(peft, loras=(replace(good.loras[0], strength="-0.5"), good.loras[1]))
    bad = replace(peft, loras=(replace(good.loras[0], strength="0,5"), good.loras[1]))

    assert check(zero, (28, 28), found) == ()
    assert fields(check(negative, (28, 28), found)) == ["format"]
    # a strength that is not a number is told on its own field; the rule still counts the LoRA
    assert fields(check(bad, (28, 28), found)) == ["lora-0-strength", "format"]


def test_the_messages_about_hidden_fields_say_they_are_in_advanced_mode(
    good: LoraMergeForm,
) -> None:
    peft = check(replace(good, file_format="peft"), (28, 28), (facts(28, te=True), facts(28)))
    svd = replace(good, mode="svd", rank="8", rank_method="sv_fro")
    needs = check(svd, (28, 28))
    point = check(replace(svd, rank_param="0,9"), (28, 28))
    wide = check(replace(svd, rank_param="2"), (28, 28))
    other = check(replace(svd, rank_method="sv_magic"), (28, 28))

    for problems in (peft, needs, point, wide, other):
        assert "Advanced mode)" in problems[0].text


def test_every_strength_zero_leaves_nothing_to_merge(good: LoraMergeForm) -> None:
    zero = replace(good, loras=tuple(replace(row, strength="0") for row in good.loras))
    problems = check(zero, (28, 28))

    assert fields(problems) == ["lora-0-strength"]
    assert "Every strength is 0" in problems[0].text and "other than 0" in problems[0].text
    one_zero = replace(good, loras=(replace(good.loras[0], strength="0"), good.loras[1]))
    assert check(one_zero, (28, 28)) == ()
    negative = replace(zero, loras=(replace(zero.loras[0], strength="-1"), zero.loras[1]))
    assert check(negative, (28, 28)) == ()  # a negative strength subtracts: something is left
    spelled = replace(zero, loras=(replace(zero.loras[0], strength="0.0"), zero.loras[1]))
    assert fields(check(spelled, (28, 28))) == ["lora-0-strength"]


def test_a_bad_strength_does_not_also_say_every_strength_is_zero(good: LoraMergeForm) -> None:
    form = replace(
        good, loras=(replace(good.loras[0], strength="0,5"), replace(good.loras[1], strength="0"))
    )

    assert not any("Every strength" in p.text for p in check(form, (28, 28)))


def test_a_lora_with_only_text_encoder_modules_is_usable(good: LoraMergeForm) -> None:
    only_te = FileFacts(True, None, lora_format="kohya", has_text_encoder=True)

    assert check(good, (28, 28), (only_te, facts(28))) == ()


def test_the_italian_messages_about_hidden_fields_say_modalita_avanzata(
    good: LoraMergeForm,
) -> None:
    from anima_merger.i18n import set_language

    peft = replace(good, file_format="peft")
    svd = replace(good, mode="svd", rank="8", rank_method="sv_fro", rank_param="2")
    set_language("it")
    try:
        problems = [
            *check(peft, (28, 28), (facts(28, te=True), facts(28))),
            *check(svd, (28, 28)),
            *check(replace(svd, rank_param=""), (28, 28)),
            *check(replace(svd, rank_param="0,9"), (28, 28)),
        ]
    finally:
        set_language("en")

    assert len(problems) == 4
    for problem in problems:
        assert "modalità avanzata)" in problem.text, problem.text
    assert "«fixed»" in problems[2].text
