"""escape_surrogates: bytes that are not UTF-8 in a name become text that can be saved."""

import os

import pytest

from anima_merger.core.escape import escape_surrogates


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("plain", "plain"),
        ("café モデル \U0001f600", "café モデル \U0001f600"),
        (os.fsdecode(b"bad\xff.safetensors"), "bad\\xff.safetensors"),
        (os.fsdecode(b"\xff\xfe"), "\\xff\\xfe"),
        ("a\ud800b", "a\\ud800b"),
        ("", ""),
    ],
)
def test_lone_surrogates_are_escaped_and_everything_else_is_kept(raw: str, expected: str) -> None:
    assert escape_surrogates(raw) == expected
    escape_surrogates(raw).encode("utf-8")  # must not raise
