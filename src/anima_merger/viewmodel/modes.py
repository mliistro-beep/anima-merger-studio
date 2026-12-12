"""Simple and Advanced mode: which fields are advanced, and what a mode shows.

Pages and widgets register their fields by key (`<page>.<field>`) with a flag that says whether
the field is advanced; Simple mode shows the others only. The registry is immutable: `register`
returns a new one. A field nobody registered is visible, so a missing registration can never
hide an option.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

from anima_merger.core.errors import AnimaMergerError

_KEY = re.compile(r"[a-z0-9][a-z0-9_.-]*")


class UiMode(StrEnum):
    SIMPLE = "simple"
    ADVANCED = "advanced"


class InvalidFieldKey(AnimaMergerError):
    """A field key that is not a lower-case name such as 'merge.low'."""


class DuplicateField(AnimaMergerError):
    """The same field registered twice with different answers."""


def mode_from_setting(stored: object) -> UiMode:
    """The mode saved in the window state; anything else is Simple."""
    return UiMode.ADVANCED if stored == UiMode.ADVANCED.value else UiMode.SIMPLE


@dataclass(frozen=True)
class FieldModes:
    """Field key -> advanced, in registration order."""

    fields: tuple[tuple[str, bool], ...] = ()

    def register(self, key: str, *, advanced: bool) -> "FieldModes":
        if not isinstance(key, str) or _KEY.fullmatch(key) is None:
            raise InvalidFieldKey(
                f"the field key {key!r} is not valid. Use lower-case letters, digits, '.', "
                "'-' or '_', such as 'merge.low'"
            )
        known = dict(self.fields)
        if key in known:
            if known[key] != advanced:
                raise DuplicateField(
                    f"the field {key!r} is already registered as "
                    f"{'advanced' if known[key] else 'simple'}. Register it once"
                )
            return self
        return FieldModes((*self.fields, (key, advanced)))

    def keys(self) -> tuple[str, ...]:
        return tuple(key for key, _ in self.fields)

    def advanced_keys(self) -> tuple[str, ...]:
        return tuple(key for key, advanced in self.fields if advanced)

    def is_visible(self, key: str, mode: UiMode) -> bool:
        if mode is UiMode.ADVANCED:
            return True
        return not dict(self.fields).get(key, False)

    def visible_keys(self, mode: UiMode) -> tuple[str, ...]:
        return tuple(key for key in self.keys() if self.is_visible(key, mode))
