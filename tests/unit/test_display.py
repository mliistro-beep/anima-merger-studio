"""Whether the app can open a window: the rule that decides what `anima-merger` does alone."""

import pytest

from anima_merger.display import display_available


@pytest.mark.parametrize(
    "environment",
    [
        {"DISPLAY": ":0"},
        {"WAYLAND_DISPLAY": "wayland-0"},
        {"DISPLAY": ":1", "WAYLAND_DISPLAY": "w"},
        {"QT_QPA_PLATFORM": "offscreen"},  # a platform chosen by hand counts as a display
        {"QT_QPA_PLATFORM": "linuxfb"},
    ],
)
def test_linux_has_a_display_when_x11_or_wayland_is_set(environment: dict[str, str]) -> None:
    assert display_available("linux", environment) is True


@pytest.mark.parametrize(
    "environment",
    [
        {},
        {"DISPLAY": ""},
        {"WAYLAND_DISPLAY": "   "},
        {"QT_QPA_PLATFORM": " "},
        {"PATH": "/usr/bin"},
    ],
)
def test_linux_has_no_display_when_neither_variable_has_a_value(
    environment: dict[str, str],
) -> None:
    assert display_available("linux", environment) is False


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_other_systems_always_have_a_display(platform: str) -> None:
    assert display_available(platform, {}) is True


def test_other_unix_systems_follow_the_linux_rule() -> None:
    assert display_available("freebsd14", {}) is False
    assert display_available("freebsd14", {"DISPLAY": ":0"}) is True
