"""Text from the file system made safe to save.

A file name that is not valid UTF-8 reaches Python with lone surrogates (`os.fsdecode` maps each
bad byte to U+DC80..U+DCFF); such text cannot be encoded as UTF-8. `escape_surrogates` writes each
of them as an escape, so the name stays recognizable and the file can always be saved.
"""

import re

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
