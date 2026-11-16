"""The schema of one explanation card."""

from typing import Any

import pytest
from pydantic import ValidationError

from anima_merger.guide.card import Card, weakest


def _fields(**changes: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "key": "bake.strength",
        "kind": "option",
        "title": "Strength",
        "what": "How strongly the LoRA is applied.",
        "effect": "0 changes nothing.",
        "when": "Lower it when the LoRA is too strong.",
        "reliability": "certo",
    }
    fields.update(changes)
    return fields


def test_valid_option_card_is_read_and_details_default_to_none() -> None:
    card = Card.model_validate(_fields())

    assert card.key == "bake.strength"
    assert card.details is None
    assert card.command == "bake"


def test_card_is_frozen() -> None:
    card = Card.model_validate(_fields())

    with pytest.raises(ValidationError):
        card.title = "other"  # type: ignore[misc]


def test_extra_field_is_refused() -> None:
    with pytest.raises(ValidationError):
        Card.model_validate(_fields(color="red"))


@pytest.mark.parametrize("reliability", ["certain", "da verificare", "", "Certo"])
def test_reliability_outside_the_three_labels_is_refused(reliability: str) -> None:
    with pytest.raises(ValidationError):
        Card.model_validate(_fields(reliability=reliability))


@pytest.mark.parametrize("reliability", ["certo", "probabile", "da_verificare"])
def test_the_three_labels_are_accepted(reliability: str) -> None:
    assert Card.model_validate(_fields(reliability=reliability)).reliability == reliability


def test_unknown_kind_is_refused() -> None:
    with pytest.raises(ValidationError):
        Card.model_validate(_fields(kind="tip"))


@pytest.mark.parametrize("field", ["title", "what", "effect"])
@pytest.mark.parametrize("value", ["", "   "])
def test_required_texts_cannot_be_blank(field: str, value: str) -> None:
    with pytest.raises(ValidationError):
        Card.model_validate(_fields(**{field: value}))


def test_texts_are_stripped() -> None:
    assert Card.model_validate(_fields(title="  Strength \n")).title == "Strength"


def test_option_card_needs_a_when() -> None:
    with pytest.raises(ValidationError, match="when"):
        Card.model_validate(_fields(when=""))


@pytest.mark.parametrize("key", ["bake.strength\n", "bake.strength "])
def test_option_key_with_trailing_whitespace_is_refused(key: str) -> None:
    with pytest.raises(ValidationError, match="key"):
        Card.model_validate(_fields(key=key))


def test_non_option_key_with_trailing_newline_is_refused() -> None:
    with pytest.raises(ValidationError, match="key"):
        Card.model_validate(_fields(key="bake.limit.x\n", kind="limit", when=None))


def test_option_card_cannot_have_a_blank_or_missing_when() -> None:
    for when in ("   ", None):
        with pytest.raises(ValidationError, match="when"):
            Card.model_validate(_fields(when=when))


def test_non_option_card_has_no_when() -> None:
    card = Card.model_validate(_fields(key="bake.error.no-lora", kind="error", when=None))

    assert card.when is None


def test_non_option_card_with_a_when_is_refused() -> None:
    with pytest.raises(ValidationError, match="when"):
        Card.model_validate(_fields(key="bake.error.no-lora", kind="error"))


def test_blank_details_are_refused() -> None:
    with pytest.raises(ValidationError):
        Card.model_validate(_fields(details="  "))


def test_details_are_kept() -> None:
    assert Card.model_validate(_fields(details="More.")).details == "More."


@pytest.mark.parametrize(
    "key", ["strength", "bake.", ".strength", "Bake.strength", "bake.--strength", "bake.a.b"]
)
def test_option_key_must_be_command_dot_long_option(key: str) -> None:
    with pytest.raises(ValidationError, match="key"):
        Card.model_validate(_fields(key=key))


@pytest.mark.parametrize("key", ["bake.warning.x", "bake.error", "bake.limit.a.b", "bake.x.name"])
def test_non_option_key_must_be_command_kind_name(key: str) -> None:
    with pytest.raises(ValidationError, match="key"):
        Card.model_validate(_fields(key=key, kind="limit", when=None))


def test_non_option_key_kind_must_match_the_kind() -> None:
    with pytest.raises(ValidationError, match="key"):
        Card.model_validate(_fields(key="bake.limit.x", kind="error", when=None))


def test_non_option_key_with_matching_kind_is_valid() -> None:
    card = Card.model_validate(_fields(key="bake.limit.max-loras", kind="limit", when=None))

    assert card.command == "bake"


def _values(*items: tuple[str, str]) -> list[dict[str, str]]:
    return [{"name": name, "reliability": label, "text": f"About {name}."} for name, label in items]


def test_values_are_kept_as_frozen_items() -> None:
    card = Card.model_validate(
        _fields(values=_values(("a", "certo"), ("b", "da_verificare")), reliability="da_verificare")
    )

    assert card.values is not None
    assert [item.name for item in card.values] == ["a", "b"]
    assert card.values[1].reliability == "da_verificare"
    with pytest.raises(ValidationError):
        card.values[0].text = "other"  # type: ignore[misc]


def test_values_default_to_none() -> None:
    assert Card.model_validate(_fields()).values is None


def test_values_cannot_be_an_empty_list() -> None:
    with pytest.raises(ValidationError, match="values"):
        Card.model_validate(_fields(values=[]))


def test_value_names_must_be_unique() -> None:
    with pytest.raises(ValidationError, match="twice"):
        Card.model_validate(_fields(values=_values(("a", "certo"), ("a", "certo"))))


def test_value_with_blank_text_or_unknown_label_is_refused() -> None:
    blank = [{"name": "a", "reliability": "certo", "text": " "}]
    wrong = [{"name": "a", "reliability": "sure", "text": "x"}]
    for values in (blank, wrong):
        with pytest.raises(ValidationError):
            Card.model_validate(_fields(values=values))


def test_values_are_only_for_options() -> None:
    with pytest.raises(ValidationError, match="values"):
        Card.model_validate(
            _fields(key="bake.limit.x", kind="limit", when=None, values=_values(("a", "certo")))
        )


def test_card_label_cannot_be_stronger_than_one_of_its_values() -> None:
    with pytest.raises(ValidationError, match="weakest"):
        Card.model_validate(
            _fields(reliability="certo", values=_values(("a", "certo"), ("b", "probabile")))
        )


def test_card_label_may_be_weaker_than_its_values() -> None:
    card = Card.model_validate(_fields(reliability="da_verificare", values=_values(("a", "certo"))))

    assert card.reliability == "da_verificare"


def test_weakest_picks_the_least_known_label() -> None:
    assert weakest("certo", "probabile") == "probabile"
    assert weakest("probabile", "da_verificare", "certo") == "da_verificare"
    assert weakest("certo") == "certo"
