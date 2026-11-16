"""The guide labels, their link with the core labels and the text shown to the user.

`core/methods_registry.py` writes the third label "da verificare su Anima"; the cards write it
`da_verificare`. This is the one place that maps between the two, and it holds the display text per
language. No fallback: a language without an entry is refused. Qt-free.
"""

from collections.abc import Mapping
from types import MappingProxyType

from anima_merger.core.methods_registry import Reliability as CoreReliability
from anima_merger.guide.card import Reliability
from anima_merger.guide.errors import UnknownGuideLanguage

_TO_CORE: Mapping[Reliability, CoreReliability] = MappingProxyType(
    {
        "certo": "certo",
        "probabile": "probabile",
        "da_verificare": "da verificare su Anima",
    }
)
_FROM_CORE: Mapping[CoreReliability, Reliability] = MappingProxyType(
    {core: label for label, core in _TO_CORE.items()}
)
# The wording of the command line help, which keeps the three labels in every language.
_DISPLAY: Mapping[str, Mapping[Reliability, str]] = MappingProxyType(
    {
        "it": MappingProxyType(
            {"certo": "certo", "probabile": "probabile", "da_verificare": "da verificare su Anima"}
        ),
        "en": MappingProxyType(
            {"certo": "certo", "probabile": "probabile", "da_verificare": "da verificare su Anima"}
        ),
    }
)


def core_reliability(label: Reliability) -> CoreReliability:
    """The label of a card as `core.methods_registry` writes it."""
    return _TO_CORE[label]


def from_core_reliability(label: CoreReliability) -> Reliability:
    """The label of a card for a label of `core.methods_registry`."""
    return _FROM_CORE[label]


def reliability_text(language: str, label: Reliability) -> str:
    """The text that shows a label to the user in a language; an unknown language is refused."""
    try:
        return _DISPLAY[language][label]
    except KeyError:
        raise UnknownGuideLanguage(
            f"there is no wording of the reliability labels for the language {language!r}. "
            f"Choose one of: {', '.join(_DISPLAY)}"
        ) from None
