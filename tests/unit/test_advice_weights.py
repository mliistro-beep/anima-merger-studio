"""The exact advice the user reads at the end of each main weights error."""

import math
from pathlib import Path

import pytest

from anima_merger.core.weights import (
    BlockWeights,
    WeightsError,
)
from anima_merger.core.weights_errors import BlockCountMismatch, WeightsTextError
from anima_merger.core.weights_presets import preset_weights, random_weights
from anima_merger.core.weights_text import parse_weights
from tests.unit.weights_helpers import profile_of

P28 = profile_of(28)
POINT = "Numbers use a point as the decimal separator (0.5, not 0,5)"


def raised(call: object) -> str:
    with pytest.raises(WeightsError) as info:
        call()  # type: ignore[operator]
    return str(info.value)


def test_a_value_that_is_not_a_number() -> None:
    text = raised(lambda: BlockWeights(P28).with_global("x"))  # type: ignore[arg-type]
    assert text.endswith("Use a number such as 0.5, with a point as the decimal separator")


@pytest.mark.parametrize("value", [math.nan, 10.5])
def test_a_value_that_is_not_finite_or_too_big(value: float) -> None:
    assert raised(lambda: BlockWeights(P28).with_global(value)).endswith("Use a value such as 0.5")


def test_a_product_beyond_the_limit() -> None:
    text = raised(lambda: BlockWeights(P28).with_block(5, 10.0).with_component("mlp", 10.0))
    assert text.endswith("Lower the weight of blocks.5 (or of what it inherits) or the mlp factor")


def test_a_range_outside_the_model_a_reversed_one_and_an_overlap() -> None:
    outside = raised(lambda: BlockWeights(P28).with_range(5, 99, 0.5))
    assert outside.endswith("Use block numbers from 0 to 27, the first not after the last")
    assert raised(lambda: BlockWeights(P28).with_range(5, 4, 0.5)) == outside.replace("5-99", "5-4")
    overlap = raised(lambda: BlockWeights(P28).with_range(0, 9, 0.1).with_range(9, 12, 0.2))
    assert overlap.endswith(
        "Use ranges that do not share a block, or give the shared block its own value"
    )
    assert raised(lambda: BlockWeights(P28).with_range(0.5, 3, 0.1)).endswith(  # type: ignore[arg-type]
        "Use block numbers such as 0 and 10"
    )


def test_unknown_names() -> None:
    assert raised(lambda: BlockWeights(P28).with_block("nope", 0.5)).endswith("Use one of them")
    assert raised(lambda: BlockWeights(P28).with_component("x", 0.5)).endswith("Use one of them")  # type: ignore[arg-type]
    assert raised(lambda: preset_weights(P28, "nope")).endswith("Choose one of them")
    assert raised(lambda: BlockWeights(P28).weight_for("nope")).endswith(
        "Use a key without the file prefix, such as blocks.5.mlp.layer1.weight"
    )
    copied = raised(lambda: BlockWeights(profile_of(40)).with_tensor("pos_embedder.seq", 0.5))
    assert copied.endswith("Choose a tensor of the blocks or of the extra groups")


def test_block_count_mismatch(tmp_path: Path) -> None:
    text = raised(lambda: BlockWeights(P28).ensure_for(profile_of(40)))
    assert text.endswith(
        "Convert the weights to the other generation first, or build weights for 40 blocks"
    )
    assert isinstance(BlockCountMismatch(text), WeightsError)


def test_a_damaged_recipe() -> None:
    text = raised(lambda: BlockWeights.from_dict(P28, {"block_count": 28, "unknown": 1}))
    assert text.endswith(
        "The recipe is damaged or was edited by hand. Save the weights again from the app"
    )


@pytest.mark.parametrize(
    ("text", "advice"),
    [
        ("nope=1", "or the key of a tensor without the file prefix"),
        ("blocks.5-99=1", "Use block numbers from 0 to 27"),
        ("blocks.10-5=1", "Write the lower block first, for example blocks.5-10"),
        ("global=1, global=2", "Give each name a single value"),
        (
            "",
            "Write global=1 for the neutral weights, or a name=number list such as "
            "global=0.5, mlp=0.8",
        ),
        (
            "global=1; mlp=1",
            "Separate the items with commas. " + POINT,
        ),
        (
            "global=abc",
            "Write a plain number such as 0.5 or -0.3. " + POINT,
        ),
        (
            "global=1, mlp",
            "Write every item as name=number, such as global=0.5. " + POINT,
        ),
        ("global=", "Write every item as name=number, such as global=0.5"),
        (
            "1,2",
            "or use the named form (global=0.5, mlp=0.8). " + POINT,
        ),
    ],
)
def test_text_errors(text: str, advice: str) -> None:
    message = raised(lambda: parse_weights(P28, text))
    assert message.endswith(advice)
    assert isinstance(WeightsTextError(message), WeightsError)


def test_decimal_commas_in_a_list() -> None:
    text = raised(lambda: parse_weights(P28, ",".join(["0", "5"] * 16)))
    assert text.endswith("Rewrite it with points, such as 0.5,0.5. " + POINT)


def test_random_and_preset_errors() -> None:
    assert raised(lambda: random_weights(P28, 1.5)).endswith("Use a whole number such as 42")  # type: ignore[arg-type]
    assert raised(lambda: random_weights(P28, -1)).endswith("Use a whole number of 0 or more")
    assert raised(lambda: random_weights(P28, 1, low=1.0, high=0.0)).endswith(
        "Use a lower bound that is not above the upper bound"
    )
