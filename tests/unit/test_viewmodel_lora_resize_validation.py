"""What the Resize LoRA page says before it runs: plain messages with what to do."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.viewmodel.form_checks import FormProblem
from anima_merger.viewmodel.lora_resize_form import LoraResizeForm
from anima_merger.viewmodel.lora_resize_validation import validate_form
from anima_merger.viewmodel.model_summary import FileFacts


@pytest.fixture
def good(tmp_path: Path) -> LoraResizeForm:
    source = tmp_path / "in.safetensors"
    source.write_bytes(b"x")
    return LoraResizeForm(lora=str(source), rank="16", out=str(tmp_path / "out.safetensors"))


def facts(
    count: int | None = 28,
    *,
    te: bool = False,
    stamp: int | None = None,
    fmt: str = "kohya",
    dit: int | None = None,
) -> FileFacts:
    """A LoRA: without blocks (count None) it has no transformer module unless `dit` says so."""
    modules = (0 if count is None else 1) if dit is None else dit
    return FileFacts(
        True, count, lora_format=fmt, has_text_encoder=te, remap_stamp_to=stamp, dit_modules=modules
    )


def fields(problems: tuple[FormProblem, ...]) -> list[str]:
    return [problem.field for problem in problems]


def text_of(problems: tuple[FormProblem, ...], field: str) -> str:
    return next(problem.text for problem in problems if problem.field == field)


def check(
    form: LoraResizeForm, count: int | None = 28, found: FileFacts | None = None
) -> tuple[FormProblem, ...]:
    return validate_form(form, count, found if found is not None else facts(count))


def test_a_good_form_has_no_problem(good: LoraResizeForm) -> None:
    assert check(good) == ()


def test_an_empty_form_asks_for_the_lora_the_rank_and_the_output() -> None:
    problems = validate_form(LoraResizeForm(), None, None)

    assert fields(problems) == ["lora", "rank", "out"]
    assert "Choose the LoRA to resize" in text_of(problems, "lora")
    assert "fixed rank method needs a rank" in text_of(problems, "rank")
    assert "Choose where" in text_of(problems, "out")


def test_a_lora_that_is_not_read_yet_or_is_not_usable_is_told(good: LoraResizeForm) -> None:
    waiting = check(good, None, None)
    missing = check(replace(good, lora="/nowhere/x.safetensors"), None, None)
    not_lora = check(replace(good, lora="/x/model.ckpt"), None, None)

    assert fields(waiting) == ["lora"] and "cannot be used yet" in waiting[0].text
    assert "wait a moment" in waiting[0].text
    assert fields(missing) == ["lora"] and "does not exist" in missing[0].text
    assert "The LoRA to resize:" in missing[0].text
    assert "only .safetensors" in not_lora[0].text


def test_a_lora_with_only_a_text_encoder_part_is_usable_as_the_core_takes_it(
    good: LoraResizeForm,
) -> None:
    only_te = facts(None, te=True)

    assert check(good, 28, only_te) == ()


def test_the_fixed_method_needs_a_rank_and_the_others_take_it_as_a_maximum(
    good: LoraResizeForm,
) -> None:
    assert "needs a rank" in text_of(check(replace(good, rank="")), "rank")
    for method, number in (("sv_fro", "0.95"), ("sv_ratio", "2"), ("sv_knee", "1")):
        dynamic = replace(good, rank="", rank_method=method, rank_param=number)
        assert check(dynamic) == ()
        assert check(replace(dynamic, rank="32")) == ()


def test_a_rank_that_is_not_a_rank_is_told_for_every_method(good: LoraResizeForm) -> None:
    for method in ("fixed", "sv_fro"):
        form = replace(good, rank_method=method, rank_param="0.9", rank="0")
        problems = check(form)
        assert fields(problems) == ["rank"]
        assert f"1 to {MAX_LORA_RANK}" in problems[0].text


def test_a_rank_above_the_one_of_the_file_is_not_a_problem(good: LoraResizeForm) -> None:
    assert check(replace(good, rank=str(MAX_LORA_RANK))) == ()  # modules keep their own rank


def test_a_method_needs_its_number_in_its_range(good: LoraResizeForm) -> None:
    dynamic = replace(good, rank_method="sv_fro")

    assert "needs a number" in text_of(check(dynamic), "rank-param")
    assert "written with a point" in text_of(
        check(replace(dynamic, rank_param="0,9")), "rank-param"
    )
    assert "above 0 and at most 1" in text_of(
        check(replace(dynamic, rank_param="1.5")), "rank-param"
    )
    assert "above 1" in text_of(
        check(replace(dynamic, rank_method="sv_ratio", rank_param="1")), "rank-param"
    )
    assert check(replace(dynamic, rank_param="0.95")) == ()


def test_a_number_kept_for_the_fixed_method_is_not_checked(good: LoraResizeForm) -> None:
    assert check(replace(good, rank_param="not a number")) == ()


def test_an_unknown_method_metadata_format_or_precision_is_told(good: LoraResizeForm) -> None:
    problems = check(
        replace(good, rank_method="sv_x", metadata="some", file_format="loha", precision="fp8")
    )

    assert fields(problems) == ["rank-method", "metadata", "format", "precision"]
    assert "not a metadata mode" in text_of(problems, "metadata")
    assert fields(check(replace(good, file_format="loha"))) == ["format"]
    assert fields(check(replace(good, precision="fp8"))) == ["precision"]
    assert fields(check(replace(good, rank_method="sv_x"))) == ["rank-method"]


def test_a_generation_below_the_blocks_of_the_file_is_told_and_not_changed(
    good: LoraResizeForm,
) -> None:
    form = replace(good, source_blocks="28")

    problems = check(form, 40)

    assert fields(problems) == ["source-blocks"]
    assert "only a generation of 40 blocks or more has" in problems[0].text
    assert check(replace(form, source_blocks="40"), 40) == ()
    assert check(replace(form, source_blocks="52"), 40) == ()
    assert check(replace(form, source_blocks=""), 40) == ()


def test_a_generation_that_is_not_one_is_told(good: LoraResizeForm) -> None:
    problems = check(replace(good, source_blocks="30"))

    assert fields(problems) == ["source-blocks"] and "must be 28, 40 or 52" in problems[0].text


def test_a_generation_is_not_checked_against_a_file_that_is_not_known(good: LoraResizeForm) -> None:
    form = replace(good, source_blocks="28")

    assert fields(check(form, None, None)) == ["lora"]


def test_peft_with_a_text_encoder_part_is_told_before_running(good: LoraResizeForm) -> None:
    form = replace(good, file_format="peft")
    with_te = facts(28, te=True)

    problems = check(form, 28, with_te)

    assert fields(problems) == ["format"]
    assert "cannot hold a text encoder part" in problems[0].text
    assert "kohya" in problems[0].text and "Leave the text encoder part out" in problems[0].text
    assert "Advanced mode" in problems[0].text
    assert check(replace(form, no_te=True), 28, with_te) == ()
    assert check(form, 28, facts(28)) == ()  # no text encoder part: PEFT is fine
    assert check(replace(good, file_format="kohya"), 28, with_te) == ()


def test_a_lora_with_only_a_text_encoder_part_cannot_leave_it_out(good: LoraResizeForm) -> None:
    only_te = facts(None, te=True)

    left_out = check(replace(good, no_te=True), 28, only_te)

    assert fields(left_out) == ["no-te"]
    assert "only a text encoder part" in left_out[0].text and "nothing" in left_out[0].text
    assert "Advanced mode" in left_out[0].text
    assert check(replace(good, no_te=True), 28, facts(28, te=True)) == ()  # blocks stay


def test_a_lora_with_only_a_text_encoder_part_cannot_go_to_peft_either(
    good: LoraResizeForm,
) -> None:
    only_te = facts(None, te=True)

    problems = check(replace(good, file_format="peft"), 28, only_te)

    assert fields(problems) == ["format"]
    assert "only a text encoder part" in problems[0].text and "kohya" in problems[0].text
    assert "tick" not in problems[0].text  # leaving it out would leave nothing
    both = check(replace(good, file_format="peft", no_te=True), 28, only_te)
    assert fields(both) == ["no-te"]


def test_the_output_must_be_a_new_safetensors_file_in_an_existing_folder(
    good: LoraResizeForm, tmp_path: Path
) -> None:
    Path(good.out).write_bytes(b"x")

    no_folder = str(tmp_path / "no" / "o.safetensors")

    assert "already exists" in text_of(check(good), "out")
    assert "must end in .safetensors" in text_of(
        check(replace(good, out=str(tmp_path / "o.bin"))), "out"
    )
    assert "folder does not exist" in text_of(check(replace(good, out=no_folder)), "out")
    assert "input files" in text_of(check(replace(good, out=good.lora)), "out")


def test_the_table_is_optional_and_must_be_a_new_csv_in_an_existing_folder(
    good: LoraResizeForm, tmp_path: Path
) -> None:
    assert check(replace(good, csv="")) == ()
    assert check(replace(good, csv="   ")) == ()
    assert check(replace(good, csv=str(tmp_path / "table.csv"))) == ()
    assert check(replace(good, csv=str(tmp_path / "TABLE.CSV"))) == ()

    exists = tmp_path / "there.csv"
    exists.write_text("x")
    wrong_suffix = check(replace(good, csv=str(tmp_path / "table.txt")))
    no_folder = check(replace(good, csv=str(tmp_path / "nofolder" / "t.csv")))
    taken = check(replace(good, csv=str(exists)))

    assert fields(wrong_suffix) == ["csv"] and "must end in .csv" in wrong_suffix[0].text
    assert fields(no_folder) == ["csv"] and "folder does not exist" in no_folder[0].text
    assert fields(taken) == ["csv"] and "already exists" in taken[0].text
    for problems in (wrong_suffix, no_folder, taken):
        assert problems[0].text.startswith(
            "The table file cannot be used (field Table file (CSV), in Advanced mode)."
        )


def test_the_table_must_not_be_the_output_file(good: LoraResizeForm) -> None:
    problems = check(replace(good, csv=good.out))

    assert "csv" in fields(problems)
    assert "must not be the output LoRA" in text_of(problems, "csv")


def test_the_problems_come_in_the_order_of_the_page(good: LoraResizeForm, tmp_path: Path) -> None:
    form = replace(
        good,
        lora="",
        rank="",
        source_blocks="30",
        out="",
        csv=str(tmp_path / "x.txt"),
    )

    assert fields(validate_form(form, None, None)) == [
        "lora",
        "rank",
        "source-blocks",
        "csv",
        "out",
    ]


def test_transformer_modules_outside_the_blocks_are_not_a_text_encoder_only_lora(
    good: LoraResizeForm,
) -> None:
    extras = facts(None, te=True, dit=1)  # no block, a final layer: the command keeps it

    assert check(replace(good, no_te=True), 28, extras) == ()
    problems = check(replace(good, file_format="peft"), 28, extras)
    assert fields(problems) == ["format"] and "tick" in problems[0].text  # the way out exists


def hidden_field_problems(good: LoraResizeForm, tmp_path: Path) -> list[FormProblem]:
    """Every message about a field that Simple mode hides (the table and Made for)."""
    exists = tmp_path / "there.csv"
    exists.write_text("x")
    return [
        *check(replace(good, csv=str(tmp_path / "table.txt"))),
        *check(replace(good, csv=str(tmp_path / "nofolder" / "t.csv"))),
        *check(replace(good, csv=str(exists))),
        *check(replace(good, csv=good.out)),
        *check(replace(good, source_blocks="28"), 40),
        *check(replace(good, source_blocks="30")),
    ]


def test_the_messages_about_the_table_and_made_for_say_they_are_in_advanced_mode(
    good: LoraResizeForm, tmp_path: Path
) -> None:
    problems = hidden_field_problems(good, tmp_path)

    assert len(problems) == 6
    for problem in problems:
        assert "Advanced mode" in problem.text, problem.text
    assert "Table file (CSV)" in problems[0].text and "Made for" in problems[4].text


def test_the_italian_messages_about_the_table_and_made_for_say_modalita_avanzata(
    good: LoraResizeForm, tmp_path: Path
) -> None:
    from anima_merger.i18n import set_language

    set_language("it")
    try:
        problems = hidden_field_problems(good, tmp_path)
    finally:
        set_language("en")

    assert len(problems) == 6
    for problem in problems:
        assert "nella modalità avanzata" in problem.text, problem.text
    assert "File della tabella (CSV)" in problems[0].text and "Fatta per" in problems[4].text


def test_the_sentence_of_convert_is_not_changed_by_it() -> None:
    from anima_merger.viewmodel.convert_choices import find, source_choices

    reason = find(source_choices(facts(40)), "28")
    assert reason is not None and "Advanced mode" not in reason.reason
