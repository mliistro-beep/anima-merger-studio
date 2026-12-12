"""The note of Simple mode on the Advanced values of the Merge LoRA form that are still in use."""

from dataclasses import replace

from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.lora_merge_form import LoraMergeForm
from anima_merger.viewmodel.lora_merge_hidden import hidden_changes, hidden_note

PLAIN = LoraMergeForm(loras=(BakeLoraRow("/a.safetensors"),))


def test_a_form_at_its_defaults_hides_nothing() -> None:
    assert hidden_changes(PLAIN) == () and hidden_note(PLAIN) == ""


def test_the_rank_method_counts_only_with_the_svd_mode() -> None:
    kept = replace(PLAIN, rank_method="sv_fro", rank_param="0.9")

    assert hidden_changes(kept) == ()
    assert hidden_changes(replace(kept, mode="svd")) == ("rank method sv_fro with the number 0.9",)
    assert "with the number ?" in hidden_changes(replace(kept, mode="svd", rank_param=" "))[0]


def test_every_advanced_value_is_listed_in_words() -> None:
    form = replace(
        PLAIN,
        loras=(
            BakeLoraRow("/a.safetensors"),
            BakeLoraRow("/b.safetensors", weights="global=0.5", source_blocks="40"),
        ),
        no_te=True,
        metadata="first",
        file_format="peft",
        precision="bf16",
        no_hash=True,
    )

    assert hidden_changes(form) == (
        "block weights of LoRA 2 (global=0.5)",
        "generation of LoRA 2: 40 blocks",
        "the text encoder part is left out",
        "metadata mode first",
        "LoRA format peft",
        "output precision bf16",
        "no hashes of the sources",
    )
    note = hidden_note(form)
    assert note.startswith("Set in Advanced mode and still in use, though hidden now: ")
    assert "; no hashes of the sources." in note
