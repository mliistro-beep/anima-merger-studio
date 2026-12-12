"""Whether the app can open a window, from the system and the environment (standard library)."""

from collections.abc import Mapping

# QT_QPA_PLATFORM: the user chose a Qt platform by hand (offscreen, linuxfb, ...): Qt needs no X11
_LINUX_DISPLAY_VARIABLES = ("DISPLAY", "WAYLAND_DISPLAY", "QT_QPA_PLATFORM")
_ALWAYS_WINDOWED = ("win32", "darwin")


def display_available(platform: str, environment: Mapping[str, str]) -> bool:
    """True when a window can be opened: Windows and macOS always; the other systems (Linux and
    the BSDs, `platform` as in `sys.platform`) when an X11 or Wayland display is set, or a Qt
    platform was chosen with QT_QPA_PLATFORM. The variable is only looked at, not checked: a
    stale DISPLAY still counts (Qt may then stop the app, see `main.py`)."""
    if platform in _ALWAYS_WINDOWED:
        return True
    return any(environment.get(name, "").strip() for name in _LINUX_DISPLAY_VARIABLES)
