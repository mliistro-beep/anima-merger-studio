"""The words the Extract LoRA page shows when a check or an extraction ends, and the notes of the
options that Simple mode hides."""

from pathlib import Path

import pytest

from anima_merger.cli_extract_format import _energy_lines
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.viewmodel.lora_extract_form import LoraExtractForm
from anima_merger.viewmodel.lora_extract_hidden import hidden_changes, hidden_note
from anima_merger.viewmodel.lora_extract_result import (
    check_headline,
    energy_kept,
    start_headline,
    written_file,
)

PLAIN = ("extract", "--base=/a", "--tuned=/b", "--out=/o/x.safetensors")
WITH_TABLE = (*PLAIN, "--csv=/o/t.csv")
ENERGY = "Energy kept: 17.4% overall (the share of the squared size of the difference ...)"


def job(status: JobStatus, exit_code: int | None = 0) -> JobSnapshot:
    return JobSnapshot(1, "x", ("extract",), status, exit_code=exit_code, error_lines=())


@pytest.mark.parametrize(
    ("snapshot", "words"),
    [
        (job(JobStatus.FINISHED), "Only the headers were read, so the energy kept is known only"),
        (job(JobStatus.FAILED, 1), "LoRA extraction would not start"),
        (job(JobStatus.FAILED, 2), "could not run"),
        (job(JobStatus.CANCELLED, 130), "cancelled"),
    ],
)
def test_the_check_headline(snapshot: JobSnapshot, words: str) -> None:
    assert words in check_headline(snapshot)


def test_the_energy_is_read_from_the_line_of_the_command() -> None:
    assert energy_kept(["Written: /o/x.safetensors", ENERGY]) == "17.4%"
    assert energy_kept(["Energy kept: 100.0% overall"]) == "100.0%"
    assert energy_kept(["  Energy kept: 5% overall"]) is None  # an indented line is not it
    assert energy_kept(["Energy kept: lots overall", "Size: 1 MB"]) is None
    assert energy_kept([]) is None


def test_the_line_the_command_prints_is_the_one_read(tmp_path: Path) -> None:
    from types import SimpleNamespace

    summary = SimpleNamespace(energy_share=0.98612, weakest=())
    result = SimpleNamespace(summary=summary, recipe=SimpleNamespace(energy_kept=None))

    lines = _energy_lines(result)  # type: ignore[arg-type]

    assert energy_kept(lines) == "98.6%"


def test_the_start_headline_says_the_file_and_the_energy() -> None:
    finished = job(JobStatus.FINISHED)
    path = Path("/o/x.safetensors")

    with_energy = start_headline(finished, path, PLAIN, ["x", ENERGY])
    without = start_headline(finished, path, PLAIN)

    assert with_energy.startswith(f"The LoRA extraction finished. File written: {path}.")
    assert "Energy kept: 17.4% of the difference" in with_energy
    assert without == f"The LoRA extraction finished. File written: {path}"
    assert "Look at the log" in start_headline(finished, None, PLAIN)


def test_the_start_headline_of_a_cancel_a_failure_and_a_table_that_failed() -> None:
    path = Path("/o/x.safetensors")

    assert "cancelled" in start_headline(job(JobStatus.CANCELLED, 130), None, PLAIN)
    failed = start_headline(job(JobStatus.FAILED, 1), None, PLAIN)
    assert failed.startswith("The LoRA extraction failed") and ".partial" in failed
    table = start_headline(job(JobStatus.FAILED, 1), path, WITH_TABLE)
    assert "complete and usable, but the table could not be written" in table


def test_a_lora_whose_table_failed_is_still_found(tmp_path: Path) -> None:
    target = tmp_path / "x.safetensors"
    target.write_bytes(b"x")

    from anima_merger.cli_op_format import written_line

    found = written_file(target, [written_line(target, 1)], job(JobStatus.FAILED, 1))

    assert found == target
    assert written_file(target, [written_line(target, 1)], job(JobStatus.FAILED, 2)) is None


def test_nothing_hidden_gives_no_note() -> None:
    assert hidden_changes(LoraExtractForm()) == () and hidden_note(LoraExtractForm()) == ""


def test_every_hidden_option_is_noted() -> None:
    form = LoraExtractForm(
        rank_method="sv_fro",
        rank_param=" 0.95 ",
        adaln=True,
        llm_adapter=True,
        file_format="peft",
        precision="fp16",
        no_hash=True,
        csv="/x/t.csv",
    )

    assert hidden_changes(form) == (
        "rank method sv_fro with the number 0.95",
        "the adaLN modules are extracted too",
        "the llm_adapter modules are extracted too",
        "LoRA format peft",
        "output precision fp16",
        "no hash of the checkpoints",
        "a table of the modules is written to 't.csv'",
    )
    assert hidden_note(form)
    assert hidden_changes(LoraExtractForm(rank_method="sv_ratio"))[0].endswith("number ?")


def test_the_energy_is_written_with_a_decimal_comma_in_italian() -> None:
    from anima_merger.i18n import set_language

    path = Path("/o/x.safetensors")
    set_language("it")
    try:
        italian = start_headline(job(JobStatus.FINISHED), path, PLAIN, [ENERGY])
    finally:
        set_language("en")
    english = start_headline(job(JobStatus.FINISHED), path, PLAIN, [ENERGY])

    assert "Energia tenuta: 17,4% della differenza" in italian
    assert "Energy kept: 17.4% of the difference" in english
    assert energy_kept([ENERGY]) == "17.4%"  # what the command printed, unchanged
