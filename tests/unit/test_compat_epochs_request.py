"""EpochsRequest: 2 to 30 epochs with one strength and one set of block weights."""

from pathlib import Path

import pytest

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.compat_epochs_request import MAX_EPOCHS, MIN_EPOCHS, EpochsRequest
from anima_merger.core.compat_errors import InvalidEpochsRequest
from anima_merger.core.io import read_header
from anima_merger.core.lora_merge_request import MergeEntry
from anima_merger.core.weights import BlockWeights
from tests.st_files import write_safetensors

PROFILE = build_profile(GENERATIONS[28])


def entries(folder: Path, count: int, **options: object) -> tuple[MergeEntry, ...]:
    return tuple(
        MergeEntry(
            read_header(write_safetensors(folder / f"e{i}.safetensors", {"x": ("F32", (1,))})),
            **options,  # type: ignore[arg-type]
        )
        for i in range(count)
    )


def test_the_limits_are_two_and_thirty() -> None:
    assert (MIN_EPOCHS, MAX_EPOCHS) == (2, 30)


def test_two_to_thirty_epochs_are_accepted(tmp_path: Path) -> None:
    for count in (2, 30):
        assert len(EpochsRequest(entries(tmp_path, count)).epochs) == count


def test_one_epoch_is_refused_with_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(InvalidEpochsRequest, match=r"1 was given.*Add at least one more"):
        EpochsRequest(entries(tmp_path, 1))


def test_more_than_thirty_epochs_are_refused_with_what_to_do(tmp_path: Path) -> None:
    with pytest.raises(InvalidEpochsRequest, match=r"31 .*at most 30.*fewer epochs"):
        EpochsRequest(entries(tmp_path, 31))


def test_different_strengths_are_refused(tmp_path: Path) -> None:
    items = entries(tmp_path, 2)
    other = MergeEntry(items[1].header, 0.5)
    with pytest.raises(InvalidEpochsRequest, match=r"same strength.*0\.5"):
        EpochsRequest((items[0], other))


def test_different_block_weights_are_refused(tmp_path: Path) -> None:
    items = entries(tmp_path, 2)
    other = MergeEntry(items[1].header, 1.0, BlockWeights(PROFILE).with_block(3, 0.5))
    with pytest.raises(InvalidEpochsRequest, match="same block weights"):
        EpochsRequest((items[0], other))


def test_no_weights_and_weights_that_change_nothing_are_the_same(tmp_path: Path) -> None:
    items = entries(tmp_path, 2)
    plain = MergeEntry(items[1].header, 1.0, BlockWeights(PROFILE))
    assert len(EpochsRequest((items[0], plain)).epochs) == 2


def test_the_same_explicit_weights_are_accepted(tmp_path: Path) -> None:
    weights = BlockWeights(PROFILE).with_block(3, 0.5)
    found = entries(tmp_path, 3, strength=0.8, weights=weights)
    assert len(EpochsRequest(found).epochs) == 3


def test_a_base_that_is_not_a_header_is_refused(tmp_path: Path) -> None:
    with pytest.raises(InvalidEpochsRequest, match="base checkpoint"):
        EpochsRequest(entries(tmp_path, 2), base="x")  # type: ignore[arg-type]


def test_the_same_file_twice_is_refused_naming_the_file(tmp_path: Path) -> None:
    items = entries(tmp_path, 2)
    with pytest.raises(
        InvalidEpochsRequest,
        match=r"given twice: 'e0\.safetensors' and 'e0\.safetensors'.*give each epoch once",
    ):
        EpochsRequest((items[0], items[1], items[0]))


def test_the_same_file_by_a_link_is_refused_too(tmp_path: Path) -> None:
    items = entries(tmp_path, 2)
    link = tmp_path / "link.safetensors"
    link.symlink_to(items[1].header.path)
    linked = MergeEntry(read_header(link))
    with pytest.raises(
        InvalidEpochsRequest, match=r"'e1\.safetensors' and 'link\.safetensors' are one file"
    ):
        EpochsRequest((items[0], items[1], linked))
