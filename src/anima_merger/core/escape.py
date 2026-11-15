"""Text from the file system made safe to save.

A file name that is not valid UTF-8 reaches Python with lone surrogates (`os.fsdecode` maps each
bad byte to U+DC80..U+DCFF); such text cannot be encoded as UTF-8. `escape_surrogates` writes each
of them as an escape, so the name stays recognizable and the file can always be saved.
"""

import re
import unicodedata

# Control, invisible (format, such as bidi overrides and zero-width joiners), surrogate,
# private-use, unassigned and line or paragraph separator characters: text that cannot be
# shown or stored faithfully.
FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Co", "Cn", "Zl", "Zp"})
_ELLIPSIS = "..."
_SURROGATES = re.compile(r"[\ud800-\udfff]")
_ESCAPED_BYTES = range(0xDC80, 0xDD00)  # what os.fsdecode gives for bytes that are not UTF-8
_FIRST_ESCAPED_BYTE = 0xDC00


def _escape(match: re.Match[str]) -> str:
    code = ord(match.group())
    if code in _ESCAPED_BYTES:
        return f"\\x{code - _FIRST_ESCAPED_BYTE:02x}"
    return f"\\u{code:04x}"


def escape_surrogates(text: str) -> str:
    """`text` with each lone surrogate shown as `\\xNN` (the original byte) or `\\uNNNN`;
    everything else, non-ASCII letters included, unchanged."""
    return _SURROGATES.sub(_escape, text)


def is_plain(text: str) -> bool:
    """True when `text` holds no character of `FORBIDDEN_CATEGORIES`: it can be shown and stored
    as it is."""
    return all(unicodedata.category(char) not in FORBIDDEN_CATEGORIES for char in text)


_FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


def csv_text_cell(text: str) -> str:
    """Outside text as a CSV cell: lone surrogates escaped (see `escape_surrogates`), and a
    leading `'` if a spreadsheet could read it as a formula (it starts with `=`, `+`, `-`, `@`,
    tab or carriage return; OWASP guidance). Numbers made by the program are never passed here."""
    text = escape_surrogates(text)
    return "'" + text if text.startswith(_FORMULA_STARTS) else text


def _code(char: str) -> str:
    code = ord(char)
    if code in _ESCAPED_BYTES:
        return f"<0x{code - _FIRST_ESCAPED_BYTE:02X}>"
    return f"<U+{code:04X}>"


def escape_for_record(name: str, *, limit: int) -> str:
    """A file name in the form a recipe records it, always the same for the same name.

    Each character of `FORBIDDEN_CATEGORIES`, and the backslash, is written as `<U+XXXX>` (its
    code point, at least 4 hexadecimal digits); a byte that was not UTF-8 (a lone surrogate from
    `os.fsdecode`) as `<0xNN>`, the byte itself. Everything else, accents and other scripts
    included, stays. A result longer than `limit` characters keeps its start and its end around
    `...`, so it has exactly `limit` characters. The form is for showing and recording, not
    reversible: a real `<` in a name stays as it is.
    """
    text = "".join(
        _code(char) if char == "\\" or unicodedata.category(char) in FORBIDDEN_CATEGORIES else char
        for char in name
    )
    if len(text) <= limit:
        return text
    head = (limit - len(_ELLIPSIS)) // 2
    tail = limit - len(_ELLIPSIS) - head
    return text[:head] + _ELLIPSIS + text[-tail:]
