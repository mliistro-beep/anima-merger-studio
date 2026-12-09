"""The card that explains a finding of the safety checks (Qt-free).

A finding has a stable `Code` and a level; its card is `checks.<level>.<code with hyphens>` in
the `checks` topic. The label of the card is the one the core gives the code; the label of one
finding is its own `reliability`, shown next to its message.
"""

from collections.abc import Mapping
from types import MappingProxyType

from anima_merger.core.safety_types import Code, Finding, Level
from anima_merger.core.safety_types import Reliability as FindingReliability
from anima_merger.guide.card import Card, Reliability
from anima_merger.guide.loader import Guide
from anima_merger.guide.topics import CHECKS

_LABELS: Mapping[FindingReliability, Reliability] = MappingProxyType(
    {
        FindingReliability.CERTAIN: "certo",
        FindingReliability.PROBABLE: "probabile",
        FindingReliability.TO_VERIFY: "da_verificare",
    }
)


def finding_key(level: Level, code: Code) -> str:
    """The key of the card of a finding with this level and code."""
    return f"{CHECKS}.{level.value}.{code.value.replace('_', '-')}"


def from_finding_reliability(reliability: FindingReliability) -> Reliability:
    """The card label of the reliability a finding carries."""
    return _LABELS[reliability]


def finding_card(guide: Guide, finding: Finding) -> Card:
    """The card of a finding; `UnknownGuideKey` when the guide has none for its level and code."""
    return guide.card(finding_key(finding.level, finding.code))
