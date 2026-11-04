"""M1.6: the registry of methods, as data."""

import dataclasses

import pytest

from anima_merger.core.methods_registry import METHODS, MethodInfo, UnknownMethod, method_info

EXPECTED = {"weighted_sum", "add_difference", "slerp", "model_stock", "cosine_a", "cosine_b"}
LABELS = {"certo", "probabile", "da verificare su Anima"}


def test_every_method_is_registered_once_with_its_own_name() -> None:
    assert set(METHODS) == EXPECTED
    assert all(info.name == name for name, info in METHODS.items())


def test_registry_entries_are_frozen_and_the_registry_is_read_only() -> None:
    info = method_info("slerp")
    with pytest.raises(dataclasses.FrozenInstanceError):
        info.name = "other"  # type: ignore[misc]
    with pytest.raises(TypeError):
        METHODS["x"] = info  # type: ignore[index]


def test_inputs_roles_and_counts() -> None:
    assert method_info("weighted_sum").roles == ("A", "B")
    assert method_info("add_difference").roles == ("A", "B", "C")
    stock = method_info("model_stock")
    assert stock.roles == ("anchor", "other")
    assert stock.variable_count
    assert stock.min_inputs == 3
    assert all(not method_info(n).variable_count for n in EXPECTED - {"model_stock"})


def test_min_inputs_matches_the_roles_for_fixed_methods() -> None:
    for info in METHODS.values():
        if not info.variable_count:
            assert info.min_inputs == len(info.roles)


def test_only_the_cosine_methods_need_a_preliminary_pass() -> None:
    assert {n for n, i in METHODS.items() if i.needs_preliminary_pass} == {"cosine_a", "cosine_b"}


def test_every_method_has_a_description_and_a_known_reliability_label() -> None:
    for info in METHODS.values():
        assert isinstance(info, MethodInfo)
        assert len(info.description) > 40
        assert info.reliability in LABELS


def test_the_slerp_description_gives_the_measured_numbers_and_the_caveat() -> None:
    text = method_info("slerp").description
    for fragment in ("0.9999", "0.3-0.6%", "0.001%", "unverified"):
        assert fragment in text
    assert "weighted sum" in text


def test_the_cosine_and_stock_descriptions_say_the_effect_is_unverified() -> None:
    for name in ("cosine_a", "cosine_b", "model_stock"):
        assert "unverified" in method_info(name).description
        assert method_info(name).reliability == "da verificare su Anima"


def test_unknown_method_is_a_typed_error_that_lists_the_choices() -> None:
    with pytest.raises(UnknownMethod, match="weighted_sum"):
        method_info("ties")


def test_add_difference_text_matches_its_probable_label() -> None:
    # "probabile" means known to work on other models: the text says so, and that Anima images
    # are unverified.
    info = method_info("add_difference")
    assert info.reliability == "probabile"
    assert "other model families" in info.description
    assert "unverified on Anima images" in info.description


def test_the_automatic_methods_are_the_ones_that_need_no_weights() -> None:
    assert {name for name, info in METHODS.items() if not info.needs_weights} == {
        "cosine_a",
        "cosine_b",
        "model_stock",
    }
    assert {name for name, info in METHODS.items() if info.needs_weights} == {
        "weighted_sum",
        "add_difference",
        "slerp",
    }
