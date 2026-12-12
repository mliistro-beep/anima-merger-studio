"""The note of Simple mode on the Advanced values of the Resize LoRA form that are still in use."""

from dataclasses import replace

from anima_merger.viewmodel.lora_resize_form import LoraResizeForm
from anima_merger.viewmodel.lora_resize_hidden import hidden_changes, hidden_note

PLAIN = LoraResizeForm(lora="/a.safetensors", rank="16")


def test_a_form_at_its_defaults_hides_nothing() -> None:
    assert hidden_changes(PLAIN) == () and hidden_note(PLAIN) == ""


def test_the_rank_method_counts_only_when_it_is_not_fixed() -> None:
    kept = replace(PLAIN, rank_param="0.9")

    assert hidden_changes(kept) == ()  # fixed: the number is not sent
    dynamic = replace(kept, rank_method="sv_fro")
    assert hidden_changes(dynamic) == ("rank method sv_fro with the number 0.9",)
    assert "with the number ?" in hidden_changes(replace(dynamic, rank_param=" "))[0]


def test_every_advanced_value_is_listed_in_words() -> None:
    form = replace(
        PLAIN,
        rank_method="sv_knee",
        rank_param="1",
        source_blocks="40",
        no_te=True,
        metadata="merged",
        file_format="peft",
        precision="bf16",
        no_hash=True,
        csv="/x/folder/table.csv",
    )

    assert hidden_changes(form) == (
        "rank method sv_knee with the number 1",
        "the generation the LoRA is made for: 40 blocks",
        "the text encoder part is left out",
        "metadata mode merged",
        "LoRA format peft",
        "output precision bf16",
        "no hash of the source",
        "a table of the modules is written to 'table.csv'",
    )
    note = hidden_note(form)
    assert note.startswith("Set in Advanced mode and still in use, though hidden now: ")
    assert "; a table of the modules is written to 'table.csv'." in note


def test_a_blank_table_or_generation_is_not_a_value() -> None:
    assert hidden_changes(replace(PLAIN, csv="  ", source_blocks=" ")) == ()


def test_the_name_of_a_table_is_shortened_not_trusted() -> None:
    long_name = "t" * 400 + ".csv"

    note = hidden_changes(replace(PLAIN, csv=f"/x/{long_name}"))[0]

    assert len(note) < 300 and note.startswith("a table of the modules is written to ")
