"""What the Convert form says is wrong before anything runs, the note and the result words."""

from dataclasses import replace
from pathlib import Path

import pytest

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.convert_form import ConvertForm, ConvertOperation
from anima_merger.viewmodel.convert_hidden import hidden_changes, hidden_note
from anima_merger.viewmodel.convert_result import (
    details_text,
    queued_text,
    start_headline,
    written_file,
)
from anima_merger.viewmodel.convert_validation import validate_form
from anima_merger.viewmodel.model_summary import FileFacts
from tests.synthetic import write_checkpoint

CHECKPOINT = FileFacts(False, 28, prefix="net.", float_dtypes=("BF16",))
LORA = FileFacts(True, 28, lora_format="kohya")


@pytest.fixture
def model(tmp_path: Path) -> Path:
    return write_checkpoint(tmp_path / "m.safetensors", blocks=28)


def form_for(model: Path, tmp_path: Path, **changes: object) -> ConvertForm:
    return replace(
        ConvertForm(file=str(model), out=str(tmp_path / "out.safetensors")),
        **changes,  # type: ignore[arg-type]
    )


def problems(form: ConvertForm, facts: FileFacts | None) -> list[tuple[str, str]]:
    return [(p.field, p.text) for p in validate_form(form, facts)]


def test_a_good_form_has_no_problem_for_every_operation(model: Path, tmp_path: Path) -> None:
    cases = [
        (ConvertOperation.PRECISION, "fp16", CHECKPOINT),
        (ConvertOperation.PREFIX, "model.diffusion_model.", CHECKPOINT),
        (ConvertOperation.LORA_FORMAT, "peft", LORA),
        (ConvertOperation.REMAP, "40", LORA),
    ]
    for operation, value, facts in cases:
        form = form_for(
            model,
            tmp_path,
            operation=operation,
            precision=value,
            prefix=value,
            lora_format=value,
            target_blocks=value,
        )
        assert problems(form, facts) == [], operation


def test_nothing_chosen_says_what_to_choose(tmp_path: Path) -> None:
    assert problems(ConvertForm(), None) == [
        ("file", "Choose the file to work on: a checkpoint or a LoRA."),
        ("out", "Choose where to save the result: a new .safetensors file."),
    ]


def test_a_path_that_is_not_a_model_file_is_told(tmp_path: Path) -> None:
    form = form_for(tmp_path / "missing.safetensors", tmp_path)

    (file_problem, *rest) = problems(form, None)

    assert file_problem[0] == "file" and file_problem[1].startswith("File: The file")
    assert "does not exist" in file_problem[1] and rest == []


def test_a_file_that_is_still_being_read_cannot_be_used_yet(model: Path, tmp_path: Path) -> None:
    (only,) = problems(form_for(model, tmp_path), None)

    assert only[0] == "file" and only[1].startswith("The file cannot be used yet.")


def test_an_operation_the_file_does_not_allow_is_refused_with_the_reason(
    model: Path, tmp_path: Path
) -> None:
    form = form_for(model, tmp_path, operation=ConvertOperation.LORA_FORMAT)

    assert problems(form, CHECKPOINT) == [
        (
            "operation",
            "Changing the format is only for LoRA files, and this file is a checkpoint. "
            "Choose another operation.",
        )
    ]
    remap = replace(form, operation=ConvertOperation.REMAP)
    assert problems(remap, CHECKPOINT)[0][1].startswith("A checkpoint is not remapped on its own")
    prefix = replace(form, operation=ConvertOperation.PREFIX)
    assert problems(prefix, LORA)[0][0] == "operation"


def test_a_value_the_file_already_has_is_refused_with_the_reason(
    model: Path, tmp_path: Path
) -> None:
    precision = form_for(model, tmp_path, precision="bf16")
    prefix = form_for(model, tmp_path, operation=ConvertOperation.PREFIX, prefix="net.")
    fmt = form_for(model, tmp_path, operation=ConvertOperation.LORA_FORMAT, lora_format="kohya")
    fp8 = form_for(model, tmp_path, precision="fp8")

    assert problems(precision, CHECKPOINT) == [
        (
            "precision",
            "This checkpoint is already stored in bf16, so there is nothing to change. "
            "Choose another precision.",
        )
    ]
    assert problems(prefix, CHECKPOINT)[0][1].startswith("This checkpoint already uses the prefix")
    assert problems(fmt, LORA)[0][1] == (
        "This LoRA is already in the kohya format. Choose the other format."
    )
    assert problems(fp8, LORA)[0][1].startswith("fp8 is only for checkpoints")


def test_a_value_that_is_in_no_list_is_told(model: Path, tmp_path: Path) -> None:
    assert problems(form_for(model, tmp_path, precision="keep"), CHECKPOINT) == [
        ("precision", "Choose the precision from the list.")
    ]
    fmt = form_for(model, tmp_path, operation=ConvertOperation.LORA_FORMAT, lora_format="x")
    assert problems(fmt, LORA) == [("format", "Choose the format from the list.")]
    prefix = form_for(model, tmp_path, operation=ConvertOperation.PREFIX, prefix="x")
    assert problems(prefix, CHECKPOINT) == [("prefix", "Choose the prefix from the list.")]


def test_remap_values_are_checked_against_the_file(model: Path, tmp_path: Path) -> None:
    remap = form_for(model, tmp_path, operation=ConvertOperation.REMAP)
    forty = FileFacts(True, 40, lora_format="kohya")

    same = problems(replace(remap, target_blocks="28"), LORA)
    assert same[0][0] == "blocks" and same[0][1].startswith("28 blocks is not larger")
    below = problems(replace(remap, source_blocks="28", target_blocks="52"), forty)
    assert below[0][0] == "source-blocks" and "cannot be made for 28" in below[0][1]
    chosen = problems(replace(remap, source_blocks=" 40 ", target_blocks="40"), LORA)
    assert chosen[0][1].startswith("40 blocks is not larger")
    bad_source = problems(replace(remap, source_blocks="x"), LORA)
    assert bad_source[0][0] == "source-blocks" and "or Automatic" in bad_source[0][1]
    bad_target = problems(replace(remap, target_blocks="41"), LORA)
    assert bad_target[0][0] == "blocks" and "28, 40 or 52" in bad_target[0][1]
    assert problems(replace(remap, source_blocks="28", target_blocks="52"), LORA) == []


def test_an_output_that_exists_or_is_the_source_is_refused(model: Path, tmp_path: Path) -> None:
    taken = tmp_path / "taken.safetensors"
    taken.write_bytes(b"x")

    base = form_for(model, tmp_path, precision="fp16")
    (existing,) = problems(replace(base, out=str(taken)), CHECKPOINT)
    (same,) = problems(replace(base, out=str(model)), CHECKPOINT)

    assert existing[0] == "out" and existing[1].startswith("The output file cannot be used.")
    assert same[0] == "out"


def test_a_not_ready_file_reports_the_output_too(model: Path, tmp_path: Path) -> None:
    form = replace(form_for(model, tmp_path), out="")

    assert [field for field, _ in problems(form, None)] == ["file", "out"]


def test_a_value_that_stopped_fitting_is_reported_not_changed(model: Path, tmp_path: Path) -> None:
    forced = form_for(model, tmp_path, precision="fp8")
    remap = form_for(model, tmp_path, operation=ConvertOperation.REMAP, source_blocks="40")

    assert [f for f, _ in problems(forced, LORA)] == ["precision"]
    assert [f for f, _ in problems(replace(forced, precision="bf16"), CHECKPOINT)] == ["precision"]
    other = replace(forced, source_blocks="40", target_blocks="28", lora_format="kohya")
    assert problems(replace(other, precision="fp16"), CHECKPOINT) == []  # not the chosen operation
    assert [f for f, _ in problems(remap, CHECKPOINT)] == ["operation"]


# -- the note of Simple mode ------------------------------------------------------------------


def test_the_note_lists_a_made_for_generation_only_for_a_remap() -> None:
    plain = ConvertForm(operation=ConvertOperation.REMAP)
    chosen = replace(plain, source_blocks=" 40 ")

    assert hidden_changes(plain) == () and hidden_note(plain) == ""
    assert hidden_changes(chosen) == ("the LoRA is taken as made for 40 blocks",)
    assert hidden_note(chosen) == (
        "Set in Advanced mode and still in use, though hidden now: the LoRA is taken as made "
        "for 40 blocks. They are not changed. Switch to Advanced mode to see or change them."
    )
    other = replace(chosen, operation=ConvertOperation.PRECISION)
    assert hidden_changes(other) == () and hidden_note(other) == ""


# -- the words of the end ---------------------------------------------------------------------


def snapshot(status: JobStatus) -> JobSnapshot:
    return JobSnapshot(1, "x", ("convert",), status, exit_code=0)


def test_the_headlines_name_the_operation_and_say_what_to_do(tmp_path: Path) -> None:
    done = snapshot(JobStatus.FINISHED)
    out = tmp_path / "o.safetensors"

    assert (
        start_headline(ConvertOperation.REMAP, done, out)
        == f"The remap finished. File written: {out}"
    )
    assert start_headline(ConvertOperation.PREFIX, done, None) == (
        "The prefix change finished. Look at the log in the Queue page for the file."
    )
    assert start_headline(ConvertOperation.PRECISION, snapshot(JobStatus.CANCELLED), None) == (
        "The precision change was cancelled; no file was kept."
    )
    failed = start_headline(ConvertOperation.LORA_FORMAT, snapshot(JobStatus.FAILED), None)
    assert failed.startswith("The format conversion failed, and no finished file was kept")
    assert "fix what they say and start again" in failed


def test_the_queued_text_follows_the_operation() -> None:
    assert queued_text(ConvertOperation.PRECISION) == (
        "The precision change is queued. Follow it in the Queue page."
    )


def test_the_written_file_is_the_target_confirmed_on_disk(tmp_path: Path) -> None:
    out = tmp_path / "o.safetensors"
    done = snapshot(JobStatus.FINISHED)

    assert written_file(out, [], done) is None
    out.write_bytes(b"x")
    assert written_file(out, [], done) == out
    assert written_file(out, [], snapshot(JobStatus.FAILED)) is None


def test_the_details_are_the_lines_and_the_error_lines_not_already_among_them() -> None:
    failed = JobSnapshot(
        1, "x", ("convert",), JobStatus.FAILED, exit_code=1, error_lines=("error: no", "why")
    )

    assert details_text(["a", "error: no"], failed) == "a\nerror: no\nwhy"
    assert details_text([], snapshot(JobStatus.FINISHED)) == ""
