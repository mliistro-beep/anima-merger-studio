"""The check of a choice that is one of the command's words, shared by the LoRA forms."""

import pytest

from anima_merger.viewmodel.lora_choices import InvalidChoice, check_choice


@pytest.mark.parametrize(
    ("field", "kind"),
    [
        ("mode", "not a mode"),
        ("metadata", "not a metadata mode"),
        ("format", "not a LoRA format"),
        ("precision", "not a precision"),
    ],
)
def test_a_value_outside_the_list_is_told_with_the_list(field: str, kind: str) -> None:
    with pytest.raises(InvalidChoice) as caught:
        check_choice("zzz", ("a", "b", "c"), field)

    assert caught.value.field == field
    assert kind in str(caught.value) and "a, b or c" in str(caught.value)


def test_a_value_in_the_list_passes() -> None:
    check_choice("b", ("a", "b"), "format")
