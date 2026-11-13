"""The request of a conflict fix: the amount, the directions, the blocks, the files, the options."""

import math
from pathlib import Path

import pytest

from anima_merger.core.compat_fix_errors import FixSameFile, InvalidCompatFixRequest
from anima_merger.core.compat_fix_request import (
    ALL_DIRECTIONS,
    INPUT_SIDE,
    OUTPUT_SIDE,
    CompatFixRequest,
)
from anima_merger.core.compat_fix_thresholds import MAX_FIX_RANK, PAPER_SOFT_AMOUNT
from anima_merger.core.io import read_header
from anima_merger.core.lora_merge_errors import InvalidLoraMergeRequest
from anima_merger.core.lora_merge_request import MetadataMode
from anima_merger.core.precision import Precision
from tests.unit.compat_fix_helpers import fix_request, two_loras


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, Path]:
    return two_loras(tmp_path)


def test_the_defaults_remove_the_whole_common_part_in_every_block(files: tuple[Path, Path]) -> None:
    request = fix_request(*files)
    assert request.amount == 1.0
    assert request.directions == ALL_DIRECTIONS == "all"
    assert request.side == OUTPUT_SIDE == "output"
    assert request.blocks is None
    assert request.precision is None
    assert request.metadata is MetadataMode.FIRST
    assert request.hash_sources is True


def test_the_soft_amount_of_the_paper_is_a_third_and_not_the_default() -> None:
    assert pytest.approx(0.5 / 1.5) == PAPER_SOFT_AMOUNT
    assert round(PAPER_SOFT_AMOUNT, 2) == 0.33


@pytest.mark.parametrize("amount", [0, 0.0, 0.33, 1, 1.0])
def test_an_amount_from_0_to_1_is_accepted(files: tuple[Path, Path], amount: float) -> None:
    assert fix_request(*files, amount=amount).amount == amount


@pytest.mark.parametrize(
    "amount", [-0.1, 1.0001, 2, math.nan, math.inf, -math.inf, True, "1", None]
)
def test_an_amount_outside_0_to_1_or_not_a_number_is_refused(
    files: tuple[Path, Path], amount: object
) -> None:
    with pytest.raises(InvalidCompatFixRequest, match="amount must be a number from 0 to 1"):
        fix_request(*files, amount=amount)


@pytest.mark.parametrize("amount", [10**400, -(10**400)])
def test_an_amount_that_is_a_huge_integer_is_refused_with_the_typed_error(
    files: tuple[Path, Path], amount: int
) -> None:
    with pytest.raises(InvalidCompatFixRequest, match="amount must be a number from 0 to 1"):
        fix_request(*files, amount=amount)


def test_the_amount_message_says_what_to_use(files: tuple[Path, Path]) -> None:
    with pytest.raises(InvalidCompatFixRequest, match=r"Use 1 to remove all.*0 to change nothing"):
        fix_request(*files, amount=3)


@pytest.mark.parametrize("directions", ["all", 1, 4, MAX_FIX_RANK])
def test_all_or_a_positive_number_of_directions_is_accepted(
    files: tuple[Path, Path], directions: object
) -> None:
    assert fix_request(*files, directions=directions).directions == directions


@pytest.mark.parametrize(
    "directions", [0, -1, True, 2.5, "some", None, "ALL", MAX_FIX_RANK + 1, 10**9]
)
def test_other_directions_are_refused(files: tuple[Path, Path], directions: object) -> None:
    with pytest.raises(InvalidCompatFixRequest, match="directions must be 'all' or a whole number"):
        fix_request(*files, directions=directions)


def test_the_directions_message_says_the_most_a_module_can_have(files: tuple[Path, Path]) -> None:
    with pytest.raises(InvalidCompatFixRequest, match=f"{MAX_FIX_RANK} at most"):
        fix_request(*files, directions=MAX_FIX_RANK + 1)


@pytest.mark.parametrize("side", ["output", "input"])
def test_the_output_and_the_input_side_are_accepted(files: tuple[Path, Path], side: str) -> None:
    assert fix_request(*files, side=side).side == side
    assert INPUT_SIDE == "input"


@pytest.mark.parametrize("side", ["both", "Output", "", None, 1, True, ["input"]])
def test_another_side_is_refused_with_what_to_use(files: tuple[Path, Path], side: object) -> None:
    with pytest.raises(InvalidCompatFixRequest, match="side must be 'output' or 'input'") as caught:
        fix_request(*files, side=side)
    assert "as in the paper" in str(caught.value) and "default" in str(caught.value)


def test_the_blocks_become_a_frozen_set(files: tuple[Path, Path]) -> None:
    request = fix_request(*files, blocks=[3, 1, 3])
    assert request.blocks == frozenset({1, 3})


@pytest.mark.parametrize("blocks", [[-1], [True], [1.5], ["2"], 3, "12"])
def test_blocks_that_are_not_block_numbers_are_refused(
    files: tuple[Path, Path], blocks: object
) -> None:
    with pytest.raises(InvalidCompatFixRequest, match="blocks to correct must be"):
        fix_request(*files, blocks=blocks)


def test_an_empty_set_of_blocks_is_refused(files: tuple[Path, Path]) -> None:
    with pytest.raises(InvalidCompatFixRequest, match="no block was chosen"):
        fix_request(*files, blocks=[])


def test_headers_are_required(files: tuple[Path, Path]) -> None:
    with pytest.raises(InvalidCompatFixRequest, match="safetensors headers read with read_header"):
        CompatFixRequest(files[0], read_header(files[1]))  # type: ignore[arg-type]
    with pytest.raises(InvalidCompatFixRequest, match="safetensors headers read with read_header"):
        CompatFixRequest(read_header(files[0]), "x")  # type: ignore[arg-type]


def test_the_same_file_twice_is_refused(files: tuple[Path, Path]) -> None:
    with pytest.raises(FixSameFile, match="are the same file"):
        fix_request(files[0], files[0])


def test_a_link_to_the_same_file_is_refused(tmp_path: Path, files: tuple[Path, Path]) -> None:
    link = tmp_path / "link.safetensors"
    link.symlink_to(files[0])
    with pytest.raises(FixSameFile, match="Choose two different LoRAs"):
        fix_request(files[0], link)


def test_the_options_of_the_output_are_those_of_the_lora_merge(files: tuple[Path, Path]) -> None:
    request = fix_request(*files, precision=Precision.BF16, metadata="minimal")
    assert request.precision is Precision.BF16
    assert request.metadata is MetadataMode.MINIMAL
    with pytest.raises(InvalidLoraMergeRequest, match="fp32, bf16 or fp16"):
        fix_request(*files, precision=Precision.FP8)
    with pytest.raises(InvalidLoraMergeRequest, match="metadata option"):
        fix_request(*files, metadata="nothing")
    with pytest.raises(InvalidLoraMergeRequest, match="whole number of blocks"):
        fix_request(*files, fix_source_blocks="x")
