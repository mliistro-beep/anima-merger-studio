"""The helpers shared by long operations."""

import pytest

from anima_merger.core.jobs import Cancelled


def test_cancelled_is_an_exception_with_a_plain_message() -> None:
    with pytest.raises(Cancelled, match="cancelled"):
        raise Cancelled
    assert not issubclass(Cancelled, ValueError)
