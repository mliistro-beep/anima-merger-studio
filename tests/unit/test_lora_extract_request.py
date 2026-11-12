"""What a LoRA extraction request accepts and refuses, before any file is read."""

from pathlib import Path

import pytest

from anima_merger.core.io import read_header
from anima_merger.core.lora_extract_errors import (
    InvalidLoraExtractRequest,
    LoraExtractError,
    RuleNeedsWholeSpectrum,
)
from anima_merger.core.lora_extract_request import (
    DEFAULT_EXTRACT_RANK,
    ExtractGroup,
    LoraExtractRequest,
)
from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.precision import Precision
from tests.unit.lora_extract_helpers import make_base


def headers(folder: Path) -> tuple[object, object]:
    return read_header(make_base(folder, "a.safetensors")), read_header(
        make_base(folder, "b.safetensors", seed=2)
    )


def test_the_defaults_are_a_fixed_rank_of_32_on_attention_and_mlp(tmp_path: Path) -> None:
    base, tuned = headers(tmp_path)
    request = LoraExtractRequest(base, tuned)  # type: ignore[arg-type]
    assert DEFAULT_EXTRACT_RANK == 32
    assert request.rule == RankRule(RankMethod.FIXED, None, 32)
    assert request.include == frozenset({ExtractGroup.ATTN_MLP})
    assert (request.file_format, request.precision, request.hash_sources) == ("kohya", None, True)


def test_groups_can_be_given_as_text_and_are_frozen(tmp_path: Path) -> None:
    base, tuned = headers(tmp_path)
    request = LoraExtractRequest(
        base,  # type: ignore[arg-type]
        tuned,  # type: ignore[arg-type]
        include=["attn_mlp", "adaln", ExtractGroup.LLM_ADAPTER],  # type: ignore[arg-type]
    )
    assert request.include == {ExtractGroup.ATTN_MLP, ExtractGroup.ADALN, ExtractGroup.LLM_ADAPTER}
    assert isinstance(request.include, frozenset)


@pytest.mark.parametrize("include", [[], ["text_encoder"], [3], "adaln", None])
def test_a_group_that_is_not_known_or_an_empty_choice_is_refused(
    tmp_path: Path, include: object
) -> None:
    base, tuned = headers(tmp_path)
    with pytest.raises(InvalidLoraExtractRequest, match="Choose"):
        LoraExtractRequest(base, tuned, include=include)  # type: ignore[arg-type]


@pytest.mark.parametrize("method", [RankMethod.SV_CUMULATIVE, RankMethod.SV_KNEE])
def test_the_rules_that_need_the_whole_spectrum_are_refused_with_the_advice(
    tmp_path: Path, method: RankMethod
) -> None:
    base, tuned = headers(tmp_path)
    with pytest.raises(RuleNeedsWholeSpectrum) as caught:
        LoraExtractRequest(base, tuned, rule=RankRule(method, 0.5, 128))  # type: ignore[arg-type]
    text = str(caught.value)
    assert method.value in text and "whole spectrum" in text
    assert "rank 128" in text and "lora-resize" in text
    assert isinstance(caught.value, InvalidLoraExtractRequest)
    assert isinstance(caught.value, LoraExtractError)


@pytest.mark.parametrize(
    "rule", [RankRule(RankMethod.SV_RATIO, 10.0, 64), RankRule(RankMethod.SV_FRO, 0.9, 64)]
)
def test_the_rules_that_need_only_the_top_values_are_accepted(
    tmp_path: Path, rule: RankRule
) -> None:
    base, tuned = headers(tmp_path)
    assert LoraExtractRequest(base, tuned, rule=rule).rule is rule  # type: ignore[arg-type]


def test_the_rule_must_be_a_rank_rule(tmp_path: Path) -> None:
    base, tuned = headers(tmp_path)
    with pytest.raises(InvalidLoraExtractRequest, match="RankRule"):
        LoraExtractRequest(base, tuned, rule=32)  # type: ignore[arg-type]


def test_the_format_and_the_precision_are_checked(tmp_path: Path) -> None:
    base, tuned = headers(tmp_path)
    with pytest.raises(InvalidLoraExtractRequest, match="kohya or peft"):
        LoraExtractRequest(base, tuned, file_format="lycoris")  # type: ignore[arg-type]
    with pytest.raises(InvalidLoraExtractRequest, match="fp8"):
        LoraExtractRequest(base, tuned, precision=Precision.FP8)  # type: ignore[arg-type]
    with pytest.raises(InvalidLoraExtractRequest, match="fp32, bf16 or fp16"):
        LoraExtractRequest(base, tuned, precision="bf16")  # type: ignore[arg-type]
    ok = LoraExtractRequest(base, tuned, precision=Precision.BF16, file_format="peft")  # type: ignore[arg-type]
    assert (ok.precision, ok.file_format) == (Precision.BF16, "peft")


def test_hash_sources_must_be_a_boolean(tmp_path: Path) -> None:
    base, tuned = headers(tmp_path)
    with pytest.raises(InvalidLoraExtractRequest, match="hash"):
        LoraExtractRequest(base, tuned, hash_sources="yes")  # type: ignore[arg-type]
