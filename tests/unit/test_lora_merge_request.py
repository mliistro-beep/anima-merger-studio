"""The request of a LoRA merge is checked when it is made."""

from pathlib import Path

import pytest

from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_merge_request import (
    LoraMergeRequest,
    MergeEntry,
    MergeMode,
    MetadataMode,
)
from anima_merger.core.precision import Precision
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from tests.unit.lora_merge_helpers import entry, make_lora


@pytest.fixture
def one(tmp_path: Path) -> MergeEntry:
    return entry(make_lora(tmp_path))


def test_the_defaults_are_the_lossless_choices(one: MergeEntry) -> None:
    request = LoraMergeRequest((one,))
    assert request.mode is MergeMode.CONCAT and request.rank is None
    assert request.metadata is MetadataMode.MERGED
    assert request.file_format == "kohya" and request.precision is None
    assert request.include_text_encoder and request.hash_sources


def test_strings_are_turned_into_the_modes(one: MergeEntry) -> None:
    request = LoraMergeRequest([one], mode="svd", rank=4, metadata="all")  # type: ignore[arg-type]
    assert request.mode is MergeMode.SVD and request.metadata is MetadataMode.ALL
    assert isinstance(request.loras, tuple)


@pytest.mark.parametrize("strength", [float("nan"), float("inf"), "1", True, None])
def test_a_strength_must_be_a_finite_number(tmp_path: Path, strength: object) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="finite number"):
        entry(make_lora(tmp_path), strength)  # type: ignore[arg-type]


def test_a_negative_strength_is_allowed(tmp_path: Path) -> None:
    assert entry(make_lora(tmp_path), -1.0).strength == -1.0


@pytest.mark.parametrize("blocks", [True, "28", 28.0])
def test_the_source_generation_must_be_a_whole_number(tmp_path: Path, blocks: object) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="whole number of blocks"):
        entry(make_lora(tmp_path), source_blocks=blocks)  # type: ignore[arg-type]


def test_at_least_one_and_at_most_the_limit(one: MergeEntry) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="at least one LoRA"):
        LoraMergeRequest(())
    with pytest.raises(InvalidLoraMergeRequest, match="two steps"):
        LoraMergeRequest((one,) * (MAX_MERGE_LORAS + 1))
    assert len(LoraMergeRequest((one,) * MAX_MERGE_LORAS).loras) == MAX_MERGE_LORAS


@pytest.mark.parametrize("rank", [None, 0, -1, 4097, True, 2.5, "4"])
def test_the_svd_mode_needs_a_rank_in_range(one: MergeEntry, rank: object) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="rank"):
        LoraMergeRequest((one,), mode=MergeMode.SVD, rank=rank)  # type: ignore[arg-type]


def test_the_concat_mode_refuses_a_rank(one: MergeEntry) -> None:
    with pytest.raises(InvalidLoraMergeRequest, match="only applies to the svd mode"):
        LoraMergeRequest((one,), rank=8)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "sum"},
        {"mode": 3},
        {"metadata": "some"},
        {"file_format": "lycoris"},
        {"precision": Precision.FP8},
        {"precision": "bf16"},
    ],
)
def test_unknown_options_are_refused_with_the_choices(
    one: MergeEntry, options: dict[str, object]
) -> None:
    with pytest.raises(InvalidLoraMergeRequest) as error:
        LoraMergeRequest((one,), **options)  # type: ignore[arg-type]
    assert "Choose" in str(error.value) or "must be fp32" in str(error.value)


def test_with_entries_returns_a_new_request(one: MergeEntry) -> None:
    request = LoraMergeRequest((one,))
    other = request.with_entries((one, one))
    assert len(other.loras) == 2 and len(request.loras) == 1


def test_the_rank_rule_is_the_last_field_so_positional_callers_stay_valid(one: MergeEntry) -> None:
    request = LoraMergeRequest((one,), MergeMode.SVD, 4, False, MetadataMode.MINIMAL)
    assert request.rank == 4 and request.include_text_encoder is False
    assert request.metadata is MetadataMode.MINIMAL and request.rank_rule is None
