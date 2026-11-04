"""MergeRequest: the number of models, and every option, are checked when it is made."""

from pathlib import Path

import pytest

from anima_merger.core.merge_errors import InvalidMergeRequest
from anima_merger.core.methods import UnknownMethod
from anima_merger.core.remap_errors import UnknownNewBlocksMode, UnknownPrefix
from tests.unit.merge_helpers import ckpt, request_for


@pytest.fixture
def three(tmp_path: Path) -> list[Path]:
    return [ckpt(tmp_path, f"{n}.safetensors", seed=i) for i, n in enumerate("abc")]


def test_the_defaults(three: list[Path]) -> None:
    request = request_for(three[:2])
    assert request.precision is None
    assert request.output_prefix == "net."
    assert request.new_blocks == "keep_a"
    assert request.seed is None
    assert request.hash_sources is True


def test_an_unknown_method_lists_the_choices(three: list[Path]) -> None:
    with pytest.raises(UnknownMethod, match="weighted_sum"):
        request_for(three[:2], "blend")


@pytest.mark.parametrize(
    ("method", "count"),
    [
        ("weighted_sum", 1),
        ("weighted_sum", 3),
        ("slerp", 3),
        ("cosine_a", 3),
        ("cosine_b", 1),
        ("add_difference", 2),
        ("add_difference", 4),
        ("model_stock", 2),
        ("model_stock", 1),
    ],
)
def test_the_number_of_models_must_fit_the_method(
    three: list[Path], tmp_path: Path, method: str, count: int
) -> None:
    paths = (three + [ckpt(tmp_path, "d.safetensors", seed=9)])[:count]
    with pytest.raises(InvalidMergeRequest, match=method) as info:
        request_for(paths, method)
    assert "Choose" in str(info.value) or "Add" in str(info.value) or "Remove" in str(info.value)


@pytest.mark.parametrize(("method", "count"), [("add_difference", 3), ("model_stock", 3)])
def test_the_right_number_of_models_is_accepted(three: list[Path], method: str, count: int) -> None:
    assert len(request_for(three[:count], method).inputs) == count


def test_model_stock_takes_any_number_of_others(three: list[Path], tmp_path: Path) -> None:
    four = [*three, ckpt(tmp_path, "d.safetensors", seed=9)]
    assert len(request_for(four, "model_stock").inputs) == 4


def test_the_output_prefix_is_one_of_the_two_or_none(three: list[Path]) -> None:
    assert request_for(three[:2], output_prefix=None).output_prefix is None
    assert request_for(three[:2], output_prefix="model.diffusion_model.").output_prefix
    with pytest.raises(UnknownPrefix, match="net."):
        request_for(three[:2], output_prefix="x.")


def test_new_blocks_is_checked(three: list[Path]) -> None:
    assert request_for(three[:2], new_blocks="from_source").new_blocks == "from_source"
    with pytest.raises(UnknownNewBlocksMode):
        request_for(three[:2], new_blocks="all")


@pytest.mark.parametrize("seed", [True, 1.5, "7"])
def test_the_seed_is_an_integer_or_none(three: list[Path], seed: object) -> None:
    with pytest.raises(InvalidMergeRequest, match="seed"):
        request_for(three[:2], seed=seed)


def test_a_request_is_immutable(three: list[Path]) -> None:
    request = request_for(three[:2])
    with pytest.raises(AttributeError):
        request.method = "slerp"  # type: ignore[misc]
