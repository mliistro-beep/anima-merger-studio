"""The note of Simple mode lists the Advanced options of the Fix conflict form that are set."""

from anima_merger.viewmodel.compat_fix_form import CompatFixForm
from anima_merger.viewmodel.compat_fix_hidden import hidden_changes, hidden_note


def test_a_default_form_has_no_note() -> None:
    assert hidden_changes(CompatFixForm()) == () and hidden_note(CompatFixForm()) == ""


def test_the_simple_fields_are_never_listed() -> None:
    form = CompatFixForm(reference="a", fix="b", out="c", amount="0.33")

    assert hidden_changes(form) == ()


def test_every_advanced_option_that_is_set_is_listed() -> None:
    form = CompatFixForm(
        side="input",
        directions="4",
        blocks="0-3",
        precision="fp32",
        metadata="all",
        no_hash=True,
        reference_blocks="28",
        fix_blocks="40",
        json="/x/report.json",
    )

    changes = hidden_changes(form)

    assert changes == (
        "the input side is corrected",
        "only the 4 strongest directions",
        "only the blocks 0-3",
        "output precision fp32",
        "metadata mode all",
        "no hash of the sources",
        "the reference is made for 28 blocks",
        "the LoRA to fix is made for 40 blocks",
        "the JSON report is written to 'report.json'",
    )
    assert hidden_note(form).startswith("Set in Advanced mode and still in use")
