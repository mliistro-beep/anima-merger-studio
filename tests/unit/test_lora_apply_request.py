"""BakeRequest and LoraEntry are checked when they are made."""

import math
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from anima_merger.core.lora_apply import BakeRequest, LoraEntry
from anima_merger.core.lora_apply_errors import InvalidBakeRequest
from anima_merger.core.precision import Precision
from anima_merger.core.remap_errors import UnknownPrefix
from anima_merger.core.source_limits import MAX_SOURCES
from tests.unit.bake_helpers import entry, make_checkpoint, make_lora, request_for


def test_a_valid_request_is_immutable(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    request = request_for(ckpt, [entry(ckpt, lora, -0.5)])
    assert request.precision is None
    assert request.output_prefix == "net."
    assert request.hash_sources is True
    with pytest.raises(FrozenInstanceError):
        request.precision = Precision.FP32  # type: ignore[misc]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_strength_must_be_finite(tmp_path: Path, bad: float) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    with pytest.raises(InvalidBakeRequest) as error:
        entry(ckpt, lora, bad)
    assert "number" in str(error.value)


@pytest.mark.parametrize("bad", [True, "1", None])
def test_a_strength_must_be_a_number(tmp_path: Path, bad: object) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    with pytest.raises(InvalidBakeRequest):
        entry(ckpt, lora, bad)  # type: ignore[arg-type]


def test_at_least_one_lora_is_needed(tmp_path: Path) -> None:
    ckpt = make_checkpoint(tmp_path)
    with pytest.raises(InvalidBakeRequest) as error:
        request_for(ckpt, [])
    assert "at least one LoRA" in str(error.value)


def test_the_number_of_loras_follows_the_recipe_limit(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    one = entry(ckpt, lora)
    assert len(request_for(ckpt, [one] * (MAX_SOURCES - 1)).loras) == MAX_SOURCES - 1
    with pytest.raises(InvalidBakeRequest) as error:
        request_for(ckpt, [one] * MAX_SOURCES)
    assert str(MAX_SOURCES - 1) in str(error.value)


def test_the_same_lora_twice_is_allowed(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    request = request_for(ckpt, [entry(ckpt, lora, 0.5), entry(ckpt, lora, 0.25)])
    assert len(request.loras) == 2


def test_the_prefix_is_one_of_the_two_or_none(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    assert request_for(ckpt, [entry(ckpt, lora)], output_prefix=None).output_prefix is None
    with pytest.raises(UnknownPrefix):
        request_for(ckpt, [entry(ckpt, lora)], output_prefix="x.")


def test_a_source_generation_must_be_a_whole_number(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    with pytest.raises(InvalidBakeRequest):
        entry(ckpt, lora, source_blocks=True)
    with pytest.raises(InvalidBakeRequest):
        entry(ckpt, lora, source_blocks="28")  # type: ignore[arg-type]


def test_the_lora_list_is_stored_as_a_tuple(tmp_path: Path) -> None:
    ckpt, lora = make_checkpoint(tmp_path), make_lora(tmp_path)
    item = entry(ckpt, lora)
    request = BakeRequest(request_for(ckpt, [item]).checkpoint, [item])  # type: ignore[arg-type]
    assert request.loras == (item,)
    assert isinstance(item, LoraEntry)
