"""The rank and the rank rule as typed, read the same way by the Merge LoRA and Resize LoRA forms
(no Qt).

A rank is a whole number from 1 to the most a LoRA holds; the length of the text is bounded
before it is converted (`int()` refuses a text of thousands of digits). The number of a rank
method is a finite number written with a point, and each method has its own range (the ranges of
the command line, `cli_rank_options`). Every failure is an `InvalidRankValue` with the field it is
about and a message that says what to do; each form turns it into its own error. The sentence for
an empty rank differs by page (the Merge LoRA page asks for it only with svd, the Resize LoRA
page with the fixed method), so the caller gives it.
"""

import math
import re
from typing import Final

from anima_merger.cli_rank_options import RANK_METHODS, RANK_PARAM_RANGES
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.core.lora_format import MAX_LORA_RANK
from anima_merger.i18n import N_, t
from anima_merger.viewmodel.bake_form import MAX_NUMBER_DIGITS
from anima_merger.viewmodel.listing import or_list

_PLAIN_NUMBER: Final = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", re.ASCII)

__all__ = [
    "RANK_METHODS",
    "InvalidRankValue",
    "number_text",
    "check_rank_method",
    "parse_rank_param_text",
    "parse_rank_text",
    "rank_param_problem",
]


class InvalidRankValue(AnimaMergerError):
    """A rank or a rank rule value that cannot be used; `field` names the field it is about."""

    def __init__(self, message: str, field: str) -> None:
        super().__init__(message)
        self.field = field


def parse_rank_text(text: str, if_empty: str) -> int:
    """The rank typed (a whole number from 1 to the most a LoRA holds); `if_empty` is the whole
    sentence for an empty field."""
    stripped = text.strip()
    # the length is bounded first: int() refuses a text of thousands of digits
    if (
        stripped.isascii()
        and stripped.isdigit()
        and len(stripped) <= MAX_NUMBER_DIGITS
        and 1 <= int(stripped) <= MAX_LORA_RANK
    ):
        return int(stripped)
    if not stripped:
        raise InvalidRankValue(if_empty, "rank")
    raise InvalidRankValue(
        t(
            "The rank must be a whole number from 1 to {maximum}, for example 32. Type a "
            "number like that",
            maximum=MAX_LORA_RANK,
        ),
        "rank",
    )


def parse_rank_param_text(text: str, *, max_chars: int | None = None) -> float:
    """The number typed for the rank method, a finite number written with a point; with
    `max_chars` a longer text is refused as not being a number."""
    stripped = text.strip()
    if not stripped:
        raise InvalidRankValue(
            t(
                "The rank method needs a number. Type it in the field Number of the method, or "
                "choose the fixed rank method (in Advanced mode)"
            ),
            "rank-param",
        )
    if (max_chars is None or len(stripped) <= max_chars) and _PLAIN_NUMBER.fullmatch(stripped):
        value = float(stripped)
        if math.isfinite(value):  # a huge exponent gives inf
            return value
    raise InvalidRankValue(
        t(
            "The number of the rank method must be a number written with a point, such as "
            "0.95. Type a number like that (in Advanced mode)"
        ),
        "rank-param",
    )


_PARAM_TEXTS: Final = {
    "above 1": N_(
        "The number {value} is not valid for {method}: it must be above 1. Type another "
        "number, or choose another rank method (in Advanced mode)"
    ),
    "above 0": N_(
        "The number {value} is not valid for {method}: it must be above 0. Type another "
        "number, or choose another rank method (in Advanced mode)"
    ),
    "above 0 and at most 1": N_(
        "The number {value} is not valid for {method}: it must be above 0 and at most 1. "
        "Type another number, or choose another rank method (in Advanced mode)"
    ),
}
_METHOD_TEXT: Final = N_(
    "{value} is not a rank method. Choose one from the list: {choices} (in Advanced mode)"
)


def rank_param_problem(method: str, value: float) -> str | None:
    """Why `value` is not valid for the method (a whole sentence), or None when it is."""
    wanted, test = RANK_PARAM_RANGES[method]
    if test(value):
        return None
    return t(_PARAM_TEXTS[wanted], value=f"{value:g}", method=method)


def check_rank_method(method: str) -> None:
    """Refuse a rank method that is not one of the command's."""
    if method not in RANK_METHODS:
        raise InvalidRankValue(
            t(_METHOD_TEXT, value=short_text(method), choices=or_list(RANK_METHODS)),
            "rank-method",
        )


def number_text(value: float) -> str:
    """A number as typed in a field: a whole number without ".0", else the shortest exact text."""
    return str(int(value)) if value == int(value) else repr(float(value))
