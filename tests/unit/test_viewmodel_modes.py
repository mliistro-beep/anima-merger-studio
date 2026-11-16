"""The registry of simple and advanced fields."""

import pytest

from anima_merger.viewmodel.modes import (
    DuplicateField,
    FieldModes,
    UiMode,
    mode_from_setting,
)


def test_an_empty_registry_shows_nothing_and_hides_nothing() -> None:
    modes = FieldModes()

    assert modes.keys() == ()
    assert modes.visible_keys(UiMode.SIMPLE) == ()


def test_simple_mode_hides_the_advanced_fields_and_advanced_shows_all() -> None:
    modes = (
        FieldModes().register("merge.method", advanced=False).register("merge.low", advanced=True)
    )

    assert modes.visible_keys(UiMode.SIMPLE) == ("merge.method",)
    assert modes.visible_keys(UiMode.ADVANCED) == ("merge.method", "merge.low")
    assert modes.advanced_keys() == ("merge.low",)
    assert modes.is_visible("merge.low", UiMode.SIMPLE) is False
    assert modes.is_visible("merge.low", UiMode.ADVANCED) is True


def test_registering_does_not_change_the_old_registry() -> None:
    first = FieldModes()

    first.register("a.b", advanced=True)

    assert first.keys() == ()


def test_registering_the_same_field_twice_the_same_way_is_fine() -> None:
    modes = FieldModes().register("a.b", advanced=True).register("a.b", advanced=True)

    assert modes.keys() == ("a.b",)


def test_registering_a_field_with_another_answer_is_an_error() -> None:
    modes = FieldModes().register("a.b", advanced=True)

    with pytest.raises(DuplicateField, match="a.b"):
        modes.register("a.b", advanced=False)


@pytest.mark.parametrize("key", ["", "  ", "has space", "A.b", None])
def test_a_bad_key_is_refused(key: object) -> None:
    with pytest.raises(ValueError, match="key"):
        FieldModes().register(key, advanced=True)  # type: ignore[arg-type]


def test_an_unknown_field_is_visible_so_nothing_disappears_by_mistake() -> None:
    assert FieldModes().is_visible("never.registered", UiMode.SIMPLE) is True


@pytest.mark.parametrize(
    ("stored", "expected"),
    [
        ("advanced", UiMode.ADVANCED),
        ("simple", UiMode.SIMPLE),
        ("garbage", UiMode.SIMPLE),
        (None, UiMode.SIMPLE),
        (3, UiMode.SIMPLE),
    ],
)
def test_the_saved_mode_is_read_safely(stored: object, expected: UiMode) -> None:
    assert mode_from_setting(stored) is expected
