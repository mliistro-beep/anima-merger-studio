"""The request of a LoRA resize is checked when it is made."""

from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_merge_request import MergeMode, MetadataMode
from anima_merger.core.lora_resize import LoraResizeRequest
from anima_merger.core.precision import Precision
from tests.unit.lora_merge_helpers import make_lora
from tests.unit.lora_resize_helpers import fixed, sv_fro


@pytest.fixture
def header(tmp_path: Path):  # type: ignore[no-untyped-def]
    return read_header(make_lora(tmp_path))


def test_the_defaults_keep_the_source_as_it_is(header) -> None:  # type: ignore[no-untyped-def]
    request = LoraResizeRequest(header, fixed(4))
    assert request.metadata is MetadataMode.FIRST and request.include_text_encoder
    assert request.file_format == "kohya" and request.precision is None and request.hash_sources
    assert request.source_blocks is None


def test_it_becomes_a_one_lora_svd_merge_with_the_same_rule(header) -> None:  # type: ignore[no-untyped-def]
    merge = LoraResizeRequest(header, sv_fro(0.9, 8), source_blocks=28).as_merge_request()
    assert merge.mode is MergeMode.SVD and merge.rank_rule == sv_fro(0.9, 8)
    (entry,) = merge.loras
    assert entry.strength == 1.0 and entry.weights is None and entry.source_blocks == 28
    assert entry.header is header
    assert LoraResizeRequest(header, fixed(4)).as_merge_request().rank == 4


def test_the_rule_must_be_a_rank_rule(header) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(InvalidLoraMergeRequest, match="RankRule"):
        LoraResizeRequest(header, 4)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "options",
    [
        {"metadata": "some"},
        {"file_format": "lycoris"},
        {"precision": Precision.FP8},
        {"source_blocks": "28"},
    ],
)
def test_the_options_are_checked_like_the_merge_ones(header, options) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(InvalidLoraMergeRequest):
        LoraResizeRequest(header, fixed(4), **options)
