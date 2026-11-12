"""The text helpers shared by the operation commands."""

import pytest

from anima_merger.cli_op_format import csv_number


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (None, ""),
        (0.123456789, "0.123457"),
        (1.0, "1.0"),
        (0.0, "0.0"),
        (0.00623412345, "0.00623412"),
        (0.0000123456789, "1.23457e-05"),
        (123456.789, "123457.0"),
    ],
)
def test_a_number_has_six_significant_digits_and_none_is_empty(
    value: float | None, text: str
) -> None:
    assert csv_number(value) == text
