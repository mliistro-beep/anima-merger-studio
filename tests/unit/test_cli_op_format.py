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


def test_a_finding_text_carries_its_reliability_label_and_is_safe() -> None:
    from anima_merger.cli_op_format import finding_text
    from anima_merger.core.safety_types import Code, Reliability, warning

    for reliability, label in (
        (Reliability.CERTAIN, "certo"),
        (Reliability.PROBABLE, "probabile"),
        (Reliability.TO_VERIFY, "da verificare su Anima"),
    ):
        found = warning(Code.TURBO_LORA, "a\x1bb", reliability)
        assert finding_text(found) == f"a\\x1bb (reliability: {label})"
