"""The explanation texts of the app, as data, without Qt (shared by the GUI and a terminal UI)."""

from anima_merger.guide.card import Card, CardValue, Kind, Reliability, weakest
from anima_merger.guide.errors import (
    GuideError,
    MalformedGuideFile,
    UnknownGuideKey,
    UnknownGuideLanguage,
)
from anima_merger.guide.labels import core_reliability, from_core_reliability, reliability_text
from anima_merger.guide.loader import Guide, available_languages, load_guide

__all__ = [
    "Card",
    "CardValue",
    "Guide",
    "GuideError",
    "Kind",
    "MalformedGuideFile",
    "Reliability",
    "UnknownGuideKey",
    "UnknownGuideLanguage",
    "available_languages",
    "core_reliability",
    "from_core_reliability",
    "load_guide",
    "reliability_text",
    "weakest",
]
