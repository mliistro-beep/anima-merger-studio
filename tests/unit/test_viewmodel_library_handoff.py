"""A LoRA of the Library added to the list of another page."""

from pathlib import Path

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.library_handoff import (
    SendTarget,
    full_text,
    page_name,
    rows_with,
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


def test_the_texts_name_the_page_and_what_to_do() -> None:
    assert page_name(SendTarget.COMPAT) == "Compatibility"
    assert "Take a LoRA out" in full_text(SendTarget.PREVIEW, 8)
    assert "8 LoRAs" in full_text(SendTarget.PREVIEW, 8)
