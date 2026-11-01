"""The names of the kinds and groups, which summaries and the CSV export rely on."""

import pytest

from anima_merger.core.inspect import FileKind
from anima_merger.core.inspect.kinds import (
    GROUP_CHECKPOINT_REJECTED,
    GROUP_LORA_REJECTED,
    GROUP_NOT_ANIMA,
    GROUP_TEXT_ENCODER,
    GROUP_UNREADABLE,
    checkpoint_group,
    lora_features,
    lora_group,
    unsupported_group,
    unsupported_lora_group,
)


def test_kinds_have_stable_text_values() -> None:
    assert [k.value for k in FileKind] == [
        "checkpoint",
        "lora",
        "text_encoder",
        "unsupported_generation",
        "not_anima",
        "lora_rejected",
        "checkpoint_rejected",
        "unreadable",
    ]


@pytest.mark.parametrize(
    ("fmt", "adaln", "te", "extra", "group"),
    [
        ("kohya", False, False, False, "kohya"),
        ("kohya", True, False, False, "kohya+adaln"),
        ("kohya", False, True, False, "kohya+te"),
        ("peft", True, False, False, "peft+adaln"),
        ("kohya", True, True, False, "kohya+adaln+te"),
        ("peft", False, False, True, "peft+extra"),
        ("kohya", True, True, True, "kohya+adaln+extra+te"),
    ],
)
def test_lora_group_is_the_format_plus_sorted_features(
    fmt: str, adaln: bool, te: bool, extra: bool, group: str
) -> None:
    assert lora_group(fmt, adaln=adaln, text_encoder=te, extra=extra) == group  # type: ignore[arg-type]


def test_checkpoint_group_names_the_blocks_and_the_variant() -> None:
    assert checkpoint_group(28, None) == "checkpoint-28"
    assert checkpoint_group(28, "semantic-connector") == "checkpoint-28-semantic-connector"


def test_unsupported_group_names_the_blocks() -> None:
    assert unsupported_group(52) == "unsupported-52"


def test_fixed_groups() -> None:
    assert GROUP_TEXT_ENCODER == "text-encoder-qwen3-0.6b"
    assert GROUP_NOT_ANIMA == "not-anima"
    assert GROUP_UNREADABLE == "unreadable"
    assert GROUP_LORA_REJECTED == "lora-rejected"
    assert GROUP_CHECKPOINT_REJECTED == "checkpoint-rejected"


def test_unsupported_lora_group_names_the_blocks_or_unknown() -> None:
    assert unsupported_lora_group(40) == "unsupported-lora-40"
    assert unsupported_lora_group(None) == "unsupported-lora-unknown"


def test_lora_features_are_sorted_and_shared_with_the_group() -> None:
    assert lora_features(adaln=True, text_encoder=True, extra=True) == ["adaln", "extra", "te"]
    assert lora_features(adaln=False, text_encoder=False, extra=False) == []
    assert lora_group("peft", adaln=True, text_encoder=True, extra=False) == "peft+adaln+te"


def test_lora_group_of_a_larger_generation_ends_with_its_blocks() -> None:
    assert lora_group("kohya", adaln=True, text_encoder=False, extra=False, blocks=40) == (
        "kohya+adaln-40"
    )
    assert lora_group("peft", adaln=False, text_encoder=False, extra=False, blocks=52) == "peft-52"
