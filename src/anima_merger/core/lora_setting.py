"""One value of a LoRA's metadata, read as untrusted text.

The training tools write their settings as text in the safetensors header, and any tool can write
anything there. A value is read by its kind and is either kept in a short, safe form or marked
"not readable" (`Setting.value` is None); nothing here raises for a bad value:

- display: free text for people to read (a comment, a model name, optimizer settings): never
  refused. It is shown escaped (`escape_for_record`: control, invisible and bidi characters become
  `<U+XXXX>`) and cut to `MAX_SETTING_CHARS`, and `Setting.shortened` says it was cut;
- text: at most `MAX_SETTING_CHARS` characters and none of the control, invisible (bidi
  overrides, zero-width), surrogate, private-use, unassigned or separator characters
  (`FORBIDDEN_CATEGORIES`); a longer or odd text is not readable, it is not cut;
- int: plain ASCII digits only (no sign, spaces, underscores or other scripts), at most
  `MAX_INT_DIGITS` of them;
- float: a plain decimal with an optional sign and exponent, at most `MAX_NUMBER_CHARS`
  characters, and finite; written back in the short form of `format(value, ".10g")`;
- the `_or_none` kinds also accept the word `None` exactly, which sd-scripts writes for a setting
  that was not used; `float_list_or_none` also accepts a bracketed list of up to `MAX_LIST_ITEMS`
  such decimals (`[1.0, 1.0]`: the learning rates of two text encoders), written back as
  `[1, 1]`.

What a value says is what the training tool declared: it is not measured on the weights.
"""

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Final, Literal

from anima_merger.core.escape import FORBIDDEN_CATEGORIES, escape_for_record

NOT_READABLE: Final = "not readable"
MAX_SETTING_CHARS: Final = 300
MAX_INT_DIGITS: Final = 15
MAX_NUMBER_CHARS: Final = 32
MAX_DISPLAY_SCAN: Final = 4096  # characters of a display text that are looked at
MAX_LIST_ITEMS: Final = 8
NONE_TEXT: Final = "None"

Kind = Literal[
    "text", "display", "int", "int_or_none", "float", "float_or_none", "float_list_or_none"
]

_INT = re.compile(rf"[0-9]{{1,{MAX_INT_DIGITS}}}")
_FLOAT = re.compile(r"-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?")


@dataclass(frozen=True)
class Setting:
    """A known metadata key and its value; `value` is None when the text could not be read."""

    key: str
    value: str | None
    shortened: bool = False

    @property
    def readable(self) -> bool:
        return self.value is not None


def _text(raw: str) -> str | None:
    if len(raw) > MAX_SETTING_CHARS:
        return None
    if any(unicodedata.category(char) in FORBIDDEN_CATEGORIES for char in raw):
        return None
    return raw


def _int(raw: str) -> str | None:
    return str(int(raw)) if _INT.fullmatch(raw) else None


def _float(raw: str) -> str | None:
    if len(raw) > MAX_NUMBER_CHARS or not _FLOAT.fullmatch(raw):
        return None
    number = float(raw)
    return f"{number:.10g}" if isfinite(number) else None


def _float_list(raw: str) -> str | None:
    """`[a, b]` of plain decimals (at most `MAX_LIST_ITEMS`) in the short form, else None."""
    if not (raw.startswith("[") and raw.endswith("]")) or len(raw) > MAX_SETTING_CHARS:
        return None
    parts = [part.strip() for part in raw[1:-1].split(",")]
    if not 1 <= len(parts) <= MAX_LIST_ITEMS:
        return None
    numbers = [_float(part) for part in parts]
    return None if None in numbers else f"[{', '.join(str(n) for n in numbers)}]"


def _value(raw: str, kind: Kind) -> str | None:
    if kind == "text":
        return _text(raw)
    if kind.endswith("_or_none") and raw == NONE_TEXT:
        return NONE_TEXT
    if kind == "float_list_or_none":
        return _float(raw) or _float_list(raw)
    return _int(raw) if kind.startswith("int") else _float(raw)


def _display(raw: str) -> tuple[str, bool]:
    """(the text escaped and at most `MAX_SETTING_CHARS` long, whether it was shortened).

    A text over `MAX_DISPLAY_SCAN` characters is first cut to its start and end, so the escape
    never walks megabytes."""
    cut = len(raw) > MAX_DISPLAY_SCAN
    if cut:
        half = MAX_DISPLAY_SCAN // 2
        raw = raw[:half] + "..." + raw[-half:]
    shown = escape_for_record(raw, limit=MAX_SETTING_CHARS)
    full = escape_for_record(raw, limit=len(raw) * 12 + 1)
    return shown, cut or len(full) > MAX_SETTING_CHARS


def read_setting(metadata: Mapping[str, str], key: str, kind: Kind) -> Setting | None:
    """The setting `key` read as `kind`, or None when the metadata has no such key."""
    raw = metadata.get(key)
    if raw is None:
        return None
    if kind == "display":
        shown, shortened = _display(raw)
        return Setting(key, shown, shortened)
    return Setting(key, _value(raw, kind))


def read_settings(
    metadata: Mapping[str, str], specs: tuple[tuple[str, Kind], ...]
) -> tuple[Setting, ...]:
    """The settings of `specs` (key, kind) that the metadata has, in the order of `specs`."""
    found = (read_setting(metadata, key, kind) for key, kind in specs)
    return tuple(setting for setting in found if setting is not None)
