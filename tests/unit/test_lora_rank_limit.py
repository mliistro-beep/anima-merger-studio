"""A rank above MAX_LORA_RANK is refused: no real LoRA is anywhere near it."""

from pathlib import Path

import pytest

from anima_merger.core.arch import build_profile, lora_generation
from anima_merger.core.lora_format import MAX_LORA_RANK, LoraShapeMismatch, parse_lora
from tests.unit.lora_helpers import altered

PROFILE = build_profile(lora_generation())


def test_the_limit_is_4096() -> None:
    assert MAX_LORA_RANK == 4096


def test_exactly_the_limit_is_accepted(tmp_path: Path) -> None:
    parsed = parse_lora(altered(tmp_path, lambda shapes: None, rank=MAX_LORA_RANK), PROFILE)
    assert {m.rank for m in parsed.modules} == {MAX_LORA_RANK}


def test_one_above_the_limit_is_refused_with_what_to_do(tmp_path: Path) -> None:
    header = altered(tmp_path, lambda shapes: None, rank=MAX_LORA_RANK + 1)
    with pytest.raises(LoraShapeMismatch) as info:
        parse_lora(header, PROFILE)
    text = str(info.value)
    assert "4097" in text and "4096" in text
    assert "far below" in text
    assert "Download it again" in text and "another" in text
    assert str(header.path) in text
