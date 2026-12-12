"""What the Fix conflict page says before it runs: plain messages with what to do."""

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from anima_merger.viewmodel.compat_fix_form import CompatFixForm
from anima_merger.viewmodel.compat_fix_validation import FileState, validate_form
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.model_summary import FileFacts


def facts(count: int | None = 28, *, stamp: int | None = None) -> FileFacts:
    return FileFacts(True, count, lora_format="kohya", remap_stamp_to=stamp, dit_modules=1)


def state(count: int | None = 28, *, stamp: int | None = None) -> FileState:
    return FileState(count, facts(count, stamp=stamp) if count is not None else None)


@pytest.fixture
def good(tmp_path: Path) -> CompatFixForm:
    for name in ("keep.safetensors", "fix.safetensors"):
        (tmp_path / name).write_bytes(b"x")
    return CompatFixForm(
        reference=str(tmp_path / "keep.safetensors"),
        fix=str(tmp_path / "fix.safetensors"),
        out=str(tmp_path / "out.safetensors"),
    )


def fields(problems: tuple[FormProblem, ...]) -> list[str]:
    return [problem.field for problem in problems]


def text_of(problems: tuple[FormProblem, ...], field: str) -> str:
    return next(problem.text for problem in problems if problem.field == field)


def check(
    form: CompatFixForm, reference: FileState | None = None, fix: FileState | None = None
) -> tuple[FormProblem, ...]:
    return validate_form(form, reference or state(), fix or state())


def test_a_good_form_has_no_problem(good: CompatFixForm) -> None:
    assert check(good) == ()


def test_an_empty_form_asks_for_the_two_loras_and_the_output() -> None:
    problems = validate_form(CompatFixForm(), FileState(None, None), FileState(None, None))

    assert fields(problems) == ["reference", "fix", "out"]
    assert "Choose the reference LoRA" in text_of(problems, "reference")
    assert "Choose the LoRA to fix" in text_of(problems, "fix")


def test_a_lora_not_read_yet_or_missing_is_told(good: CompatFixForm) -> None:
    waiting = check(good, FileState(None, None))
    missing = check(replace(good, fix="/nowhere/x.safetensors"), None, FileState(None, None))

    assert fields(waiting) == ["reference"] and "wait a moment" in waiting[0].text
    assert fields(missing) == ["fix"] and "The LoRA to fix:" in missing[0].text
    assert "does not exist" in missing[0].text


def test_the_same_file_twice_is_refused(good: CompatFixForm, tmp_path: Path) -> None:
    same = check(replace(good, fix=good.reference))
    link = tmp_path / "link.safetensors"
    link.symlink_to(tmp_path / "keep.safetensors")
    through_a_link = check(replace(good, fix=str(link)))

    assert fields(same) == ["fix"] and "the same file" in same[0].text
    assert "Choose two different LoRAs" in same[0].text
    assert "the same file" in text_of(through_a_link, "fix")


def test_two_generations_are_refused_with_what_to_do(good: CompatFixForm) -> None:
    problems = check(good, state(28), state(40))

    assert fields(problems) == ["fix"]
    assert "28 blocks" in problems[0].text and "40 blocks" in problems[0].text
    assert "Convert and remap page" in problems[0].text


def test_the_stamp_or_the_chosen_generation_decides_as_in_the_core(good: CompatFixForm) -> None:
    stamped = check(good, state(28, stamp=40), state(40))
    chosen = check(replace(good, reference_blocks="40"), state(28), state(40))
    told = check(replace(good, fix_blocks="40"), state(28), state(28))

    assert stamped == () and chosen == ()
    assert fields(told) == ["fix"] and "40 blocks" in told[0].text


def test_a_generation_below_the_blocks_of_the_file_is_refused(good: CompatFixForm) -> None:
    problems = check(replace(good, reference_blocks="28"), state(40), state(40))

    assert fields(problems) == ["reference-blocks"]
    assert "Reference made for" in problems[0].text and "40" in problems[0].text


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        ({"amount": "x"}, "amount"),
        ({"directions": "0"}, "directions"),
        ({"blocks": "a"}, "blocks"),
        ({"side": "x"}, "side"),
        ({"metadata": "x"}, "metadata"),
        ({"precision": "x"}, "precision"),
        ({"reference_blocks": "x"}, "reference-blocks"),
        ({"fix_blocks": "x"}, "fix-blocks"),
    ],
)
def test_each_wrong_value_is_told_on_its_field(
    good: CompatFixForm, changes: dict[str, Any], field: str
) -> None:
    assert fields(check(replace(good, **changes))) == [field]


def test_blocks_the_generation_does_not_have_are_refused(good: CompatFixForm) -> None:
    problems = check(replace(good, blocks="0-3,30"))
    fine = check(replace(good, blocks="0-3,30"), state(40), state(40))

    assert fields(problems) == ["blocks"]
    assert "30" in problems[0].text and "0 to 27" in problems[0].text
    assert fine == ()


def test_the_json_is_a_new_json_file_and_not_the_output(
    good: CompatFixForm, tmp_path: Path
) -> None:
    (tmp_path / "old.json").write_text("{}")
    wrong_suffix = check(replace(good, json=str(tmp_path / "r.txt")))
    taken = check(replace(good, json=str(tmp_path / "old.json")))
    as_out = check(replace(good, json=good.out))

    assert fields(wrong_suffix) == ["json"] and "JSON file" in wrong_suffix[0].text
    assert fields(taken) == ["json"] and "already exists" in taken[0].text
    assert fields(as_out) == ["json"] and "must not be the output" in as_out[0].text
    assert check(replace(good, json=str(tmp_path / "new.json"))) == ()


def test_the_output_must_be_new_and_not_a_source(good: CompatFixForm) -> None:
    problems = check(replace(good, out=good.fix))

    assert fields(problems) == ["out"]


def test_a_missing_reference_is_told_with_its_name(good: CompatFixForm) -> None:
    problems = check(replace(good, reference="/nowhere/r.safetensors"), FileState(None, None))

    assert fields(problems) == ["reference"]
    assert (
        problems[0].text.startswith("The reference LoRA:") and "does not exist" in problems[0].text
    )


def test_a_file_that_vanishes_while_compared_is_compared_by_its_path(
    good: CompatFixForm, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(first: str, second: str) -> bool:
        raise FileNotFoundError(first)

    monkeypatch.setattr("anima_merger.viewmodel.compat_fix_validation.os.path.samefile", gone)

    assert check(good) == ()
    assert fields(check(replace(good, fix=good.reference))) == ["fix"]


def test_a_copy_of_the_reference_is_left_to_the_hashes_of_start(
    good: CompatFixForm, tmp_path: Path
) -> None:
    copy = tmp_path / "copy.safetensors"
    copy.write_bytes((tmp_path / "keep.safetensors").read_bytes())

    assert check(replace(good, fix=str(copy))) == ()  # the form cannot see the content


def test_the_json_problems_say_that_check_can_run(good: CompatFixForm, tmp_path: Path) -> None:
    (tmp_path / "old.json").write_text("{}")

    for json in (str(tmp_path / "old.json"), good.out):
        (problem,) = check(replace(good, json=json))
        assert problem.field == "json" and "only Start writes the report" in problem.text
