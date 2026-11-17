"""What Simple mode must say about the Advanced options of a bake that are not at their default."""

from dataclasses import replace
from typing import Any

import pytest

from anima_merger.viewmodel.bake_form import BakeForm, BakeLoraRow
from anima_merger.viewmodel.bake_hidden import hidden_changes, hidden_note

FORM = BakeForm(loras=(BakeLoraRow("a", strength="0.5"), BakeLoraRow("b", weights="global=1")))


def test_a_form_at_its_defaults_hides_nothing() -> None:
    assert hidden_changes(FORM) == () and hidden_changes(BakeForm()) == ()
    assert hidden_note(FORM) == ""


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"precision": "bf16"}, "precision bf16"),
        ({"keep_prefix": True}, "key prefix of the checkpoint"),
        ({"no_hash": True}, "no hashes"),
        ({"te_dir": " /x/te "}, "text encoder folder '/x/te'"),
    ],
)
def test_each_changed_option_is_listed_once(changes: dict[str, Any], words: str) -> None:
    found = hidden_changes(replace(FORM, **changes))

    assert len(found) == 1 and words in found[0]


def test_the_weights_and_the_generation_name_their_lora() -> None:
    rows = (BakeLoraRow("a"), BakeLoraRow("b", weights="global=0.5", source_blocks="40"))

    found = hidden_changes(replace(FORM, loras=rows))

    assert found == (
        "block weights of LoRA 2 (global=0.5)",
        "generation of LoRA 2: 40 blocks",
    )


def test_the_note_lists_everything_and_says_nothing_was_changed() -> None:
    note = hidden_note(replace(FORM, precision="fp16", no_hash=True))

    assert "precision fp16; no hashes" in note
    assert "not changed" in note and "Advanced mode" in note


def test_a_very_long_text_encoder_path_is_shortened() -> None:
    found = hidden_changes(replace(FORM, te_dir="/x/" + "y" * 500))

    assert len(found) == 1 and len(found[0]) < 200
