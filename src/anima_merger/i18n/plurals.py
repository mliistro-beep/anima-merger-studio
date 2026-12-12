"""The plural rule of each language: how many forms a text has and which one a count takes.

A new language adds one entry here (and its folder of texts, and its entry in `LANGUAGES`).
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from anima_merger.runtime.language import Language


@dataclass(frozen=True, slots=True)
class PluralRule:
    forms: int  # how many forms a plural text of the language has
    index: Callable[[int], int]  # the form (0-based) a count takes


def _one_or_other(count: int) -> int:
    """English and Italian: the first form for exactly one, the second for anything else."""
    return 0 if count == 1 else 1


_TWO_FORMS: Final = PluralRule(2, _one_or_other)

PLURAL_RULES: Final[Mapping[Language, PluralRule]] = MappingProxyType(
    {"en": _TWO_FORMS, "it": _TWO_FORMS}
)
