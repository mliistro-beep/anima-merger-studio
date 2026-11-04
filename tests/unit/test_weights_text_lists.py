"""The plain list: decimal commas pasted by mistake, and other separators."""

import pytest

from anima_merger.core.weights_errors import WeightsTextError
from anima_merger.core.weights_text import parse_weights
from tests.unit.weights_helpers import profile_of

N = len(profile_of(28).block_order)


def listing(values: list[str]) -> str:
    return ",".join(values)


@pytest.mark.parametrize(
    "values",
    [
        ["0", "5"] * (N // 2),
        ["0", "1"] * (N // 2),
        ["0", "3", "0", "75"] * (N // 4),
        ["2"] * N,
        ["-2"] + ["0"] * (N - 1),
        ["1", "1", "7", "1"] + ["1"] * (N - 4),
    ],
)
def test_a_list_of_bare_integers_that_looks_like_decimal_commas_is_refused(
    values: list[str],
) -> None:
    with pytest.raises(WeightsTextError) as info:
        parse_weights(profile_of(28), listing(values))
    assert "point" in str(info.value)
    assert "0.5" in str(info.value)


@pytest.mark.parametrize(
    "values",
    [
        ["1", "1", "0", "0"] * (N // 4),
        ["1", "0"] * (N // 2),
        ["0"] * N,
        ["1"] * N,
        ["0", "0", "1", "1"] * (N // 4),
        ["0.0", "1.0"] * (N // 2),
        ["0.5"] * N,
        ["0", "1.0"] * (N // 2),
        ["+1"] + ["1"] * (N - 1),
    ],
)
def test_plain_on_off_lists_and_explicit_decimals_pass(values: list[str]) -> None:
    assert len(parse_weights(profile_of(28), listing(values)).blocks) == N


def test_a_semicolon_gets_the_same_hint() -> None:
    with pytest.raises(WeightsTextError) as info:
        parse_weights(profile_of(28), ";".join(["0.5"] * N))
    assert "point" in str(info.value) and "comma" in str(info.value)
    with pytest.raises(WeightsTextError) as named:
        parse_weights(profile_of(28), "global=0.5; mlp=1")
    assert "point" in str(named.value)
