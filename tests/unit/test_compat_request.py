"""CompatRequest: 2 to 8 LoRAs, an optional base checkpoint, and typed errors with advice."""

from pathlib import Path

import pytest

from anima_merger.core.compat_errors import InvalidCompatRequest
from anima_merger.core.compat_request import MAX_COMPAT_LORAS, CompatRequest
from anima_merger.core.lora_merge_request import LoraMergeRequest
from tests.unit.lora_merge_helpers import entry, make_lora


def entries(folder: Path, count: int) -> list:  # type: ignore[type-arg]
    return [entry(make_lora(folder, f"l{i}.safetensors", seed=i)) for i in range(count)]


def test_the_most_loras_a_check_takes_is_eight() -> None:
    assert MAX_COMPAT_LORAS == 8


def test_two_to_eight_loras_are_accepted(tmp_path: Path) -> None:
    for count in (2, MAX_COMPAT_LORAS):
        request = CompatRequest(tuple(entries(tmp_path, count)))
        assert len(request.loras) == count
        assert request.base is None


def test_one_lora_is_refused_with_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(InvalidCompatRequest, match=r"Add at least one more"):
        CompatRequest(tuple(entries(tmp_path, 1)))


def test_no_lora_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidCompatRequest, match="0 were given"):
        CompatRequest(())


def test_more_than_eight_loras_are_refused_with_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(InvalidCompatRequest, match=r"at most 8.*groups"):
        CompatRequest(tuple(entries(tmp_path, MAX_COMPAT_LORAS + 1)))


def test_a_base_that_is_not_a_header_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidCompatRequest, match="base checkpoint"):
        CompatRequest(tuple(entries(tmp_path, 2)), base="x.safetensors")  # type: ignore[arg-type]


def test_the_merge_request_has_the_same_entries(tmp_path: Path) -> None:
    items = tuple(entries(tmp_path, 3))
    merge = CompatRequest(items).merge_request()
    assert isinstance(merge, LoraMergeRequest)
    assert merge.loras == items
