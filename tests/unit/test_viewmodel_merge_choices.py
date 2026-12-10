"""The words of the Merge page: methods, roles and presets."""

import pytest

from anima_merger.core.methods_registry import METHODS
from anima_merger.core.weights_presets import PRESETS
from anima_merger.guide import load_guide
from anima_merger.i18n import set_language
from anima_merger.viewmodel.merge_choices import (
    SIMPLE_METHODS,
    method_label,
    method_names,
    method_words,
    models_range,
    preset_description,
    preset_words,
    role_text,
)
from anima_merger.viewmodel.merge_form import MODEL_SLOTS


def test_the_simple_methods_exist_and_are_three() -> None:
    assert len(SIMPLE_METHODS) == 3
    assert set(SIMPLE_METHODS) <= set(METHODS)
    assert SIMPLE_METHODS[0] == "weighted_sum"


@pytest.mark.parametrize("name", list(METHODS))
def test_every_method_has_a_label_with_its_name_and_words(name: str) -> None:
    assert name in method_label(name)
    assert len(method_words("en", name)) > 40
    assert len(method_words("it", name)) > 40


def test_the_labels_tell_blend_from_automatic() -> None:
    assert method_label("weighted_sum").startswith("Blend")
    assert method_label("model_stock").startswith("Automatic")
    assert method_label("cosine_a").startswith("Automatic")


@pytest.mark.parametrize("language", ["en", "it"])
@pytest.mark.parametrize("name", list(METHODS))
def test_the_words_say_how_many_models_are_needed(name: str, language: str) -> None:
    low, high = models_range(name)

    assert f"{low}" in method_words(language, name)
    assert 2 <= low <= high <= MODEL_SLOTS


def test_the_words_come_from_the_guide_in_the_language_asked() -> None:
    english = method_words("en", "weighted_sum")
    set_language("it")  # the count follows the language of the app, the card the one asked
    italian = method_words("it", "weighted_sum")

    assert english.startswith(load_guide("en").card("merge.limit.method-weighted-sum").what)
    assert italian.startswith(load_guide("it").card("merge.limit.method-weighted-sum").what)
    assert english != italian
    assert "Richiede 2 modelli" in italian and "It takes 2 models" in english


def test_an_unknown_language_gets_the_english_count_and_the_guide_message() -> None:
    assert method_words("fr", "slerp").endswith("It takes 2 models.")


def test_the_number_of_models_follows_the_method() -> None:
    assert models_range("weighted_sum") == (2, 2)
    assert models_range("slerp") == (2, 2)
    assert models_range("add_difference") == (3, 3)
    assert models_range("model_stock") == (3, 3)


def test_simple_mode_lists_three_methods_and_advanced_all_of_them() -> None:
    assert method_names(simple=True, current="weighted_sum") == SIMPLE_METHODS
    assert method_names(simple=False, current="weighted_sum") == tuple(METHODS)


def test_a_method_chosen_in_advanced_mode_stays_in_the_simple_list() -> None:
    names = method_names(simple=True, current="slerp")

    assert names == (*SIMPLE_METHODS, "slerp")


def test_roles_are_the_letter_and_the_role_of_the_method() -> None:
    assert role_text("weighted_sum", 0) == "A"
    assert role_text("weighted_sum", 1) == "B"
    assert role_text("model_stock", 0) == "A (anchor)"
    assert role_text("model_stock", 2) == "C (other)"


@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_has_words(name: str) -> None:
    assert preset_words(name, "en").startswith(PRESETS[name].description)


def test_the_flat_preset_says_that_an_empty_upper_value_gives_b() -> None:
    words = preset_words("flat", "en")

    assert "Upper value" in words and "B unchanged" in words and "0.5" in words
    assert "B unchanged" not in preset_words("ramp_up", "en")


def test_no_preset_has_words_too_in_both_languages() -> None:
    assert "automatic" in preset_words("", "en").lower()
    assert "automatici" in preset_words("", "it").lower()
    assert preset_words("", "en") == load_guide("en").card("merge.limit.no-preset").what


def test_every_preset_is_described_in_the_language_of_the_app() -> None:
    english = [preset_description(name) for name in PRESETS]
    set_language("it")
    italian = [preset_description(name) for name in PRESETS]

    assert english == [preset.description for preset in PRESETS.values()]
    assert all(text and text != plain for text, plain in zip(italian, english, strict=True))


def test_every_role_the_core_names_with_a_word_has_a_translation() -> None:
    words = {role for info in METHODS.values() for role in info.roles if len(role) > 1}
    set_language("it")

    assert words == {"anchor", "other"}
    assert role_text("model_stock", 0) == "A (àncora)"
    assert role_text("model_stock", 2) == "C (altro)"
    assert role_text("weighted_sum", 2) == "C (B)"  # a field the method does not use


def test_the_methods_and_their_count_are_worded_in_italian() -> None:
    set_language("it")

    assert method_label("weighted_sum") == "Miscela (weighted_sum)"
    assert "Richiede 2 modelli." in method_words("it", "weighted_sum")
    assert method_words("it", "model_stock").endswith("Richiede 3 modelli.")


def test_a_method_that_takes_a_range_of_models_says_from_and_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anima_merger.viewmodel import merge_choices

    monkeypatch.setattr(merge_choices, "models_range", lambda name: (2, 3))

    assert method_words("en", "slerp").endswith("It takes 2 to 3 models.")
    set_language("it")
    assert method_words("it", "slerp").endswith("Richiede da 2 a 3 modelli.")
