"""A LoRA of the Library added to the list of another page."""

from pathlib import Path

import pytest

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.convert_choices import lora_remap_reason
from anima_merger.viewmodel.library_handoff import (
    SendTarget,
    full_text,
    page_name,
    replace_question,
    rows_with,
    same_file,
)

NEW = Path("/l/acl/acl.safetensors")


def test_the_lora_fills_an_empty_row_first() -> None:
    rows = (BakeLoraRow("/l/a.safetensors", "0.5"), BakeLoraRow(""), BakeLoraRow(""))
    assert rows_with(rows, NEW, 4) == (rows[0], BakeLoraRow(str(NEW)), rows[2])


def test_the_lora_goes_at_the_end_then_the_list_is_full() -> None:
    rows = (BakeLoraRow("/l/a.safetensors"),)
    assert rows_with(rows, NEW, 2) == (rows[0], BakeLoraRow(str(NEW)))
    assert rows_with((*rows, BakeLoraRow("/l/b.safetensors")), NEW, 2) is None
    assert rows_with((), NEW, 2) == (BakeLoraRow(str(NEW)),)


def test_a_lora_already_there_is_not_added_twice() -> None:
    rows = (BakeLoraRow(f" {NEW} ", "0.7"),)
    assert rows_with(rows, NEW, 1) == rows


@pytest.mark.parametrize(
    ("blocks", "reason"),
    [(28, None), (40, None), (52, "largest generation"), (None, "could not be worked out")],
)
def test_only_a_lora_with_a_larger_generation_can_be_remapped(
    blocks: int | None, reason: str | None
) -> None:
    found = lora_remap_reason(blocks)

    assert found is None if reason is None else found is not None and reason in found


def test_the_question_names_the_file_that_is_replaced_and_the_output() -> None:
    old, same = "/l/old.safetensors", f" {NEW} "

    assert replace_question("", "", NEW) == replace_question(same, "/o/x.safetensors", NEW) == ""
    plain = replace_question(old, " ", NEW)
    assert "old.safetensors" in plain and "acl.safetensors" in plain and "Output" not in plain
    assert "Output" in replace_question(old, "/o/x.safetensors", NEW)


def test_files_with_the_same_name_are_told_apart_by_their_folder() -> None:
    question = replace_question(
        "/l/run-a/model.safetensors", "", Path("/l/run-b/model.safetensors")
    )

    assert "/l/run-a/model.safetensors" in question and "/l/run-b/model.safetensors" in question


def test_a_path_written_from_the_home_folder_is_the_same_file() -> None:
    assert same_file("~/lora.safetensors", Path.home() / "lora.safetensors")
    assert not same_file(" ", NEW)


def test_the_texts_name_the_page_and_what_to_do() -> None:
    assert page_name(SendTarget.COMPAT) == "Compatibility"
    assert "Take a LoRA out" in full_text(SendTarget.PREVIEW, 8)
    assert "8 LoRAs" in full_text(SendTarget.PREVIEW, 8)
