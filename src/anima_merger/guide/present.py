"""A card as the lines a window shows (no Qt); a missing card becomes a message, never an error.

The headings of the sections are part of the explanation and follow its language. The reliability
label is shown with `guide.labels.reliability_text`.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from anima_merger.core.io import short_text
from anima_merger.guide.card import Card
from anima_merger.guide.command_line import command_line_of
from anima_merger.guide.errors import GuideError
from anima_merger.guide.loader import Guide, load_guide

SECTION_HEADINGS: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "it": MappingProxyType(
            {
                "what": "Che cosa fa",
                "effect": "Effetto tipico",
                "when": "Quando usarlo",
                "details": "Dettagli",
                "values": "Valori",
                "reliability": "Affidabilità",
                "command_line": "Riga di comando",
            }
        ),
        "en": MappingProxyType(
            {
                "what": "What it does",
                "effect": "Typical effect",
                "when": "When to use it",
                "details": "Details",
                "values": "Values",
                "reliability": "Reliability",
                "command_line": "Command line",
            }
        ),
    }
)
_NOT_FOUND_TITLE = "No explanation"


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


@dataclass(frozen=True)
class ValueView:
    name: str
    reliability: str  # already in words
    text: str


@dataclass(frozen=True)
class CardView:
    """What the help card shows. `found` False: only `title` and `message` are meaningful."""

    found: bool
    title: str
    sections: tuple[Section, ...] = ()
    values_heading: str = ""
    values: tuple[ValueView, ...] = ()
    message: str = ""
    command_line_heading: str = ""
    command_line: str = ""  # the option of the terminal, empty for a card that is not an option

    def as_text(self) -> str:
        """The whole card as plain text (for copying)."""
        if not self.found:
            return f"{self.title}\n\n{self.message}"
        lines = [self.title]
        if self.command_line:
            lines.append(f"{self.command_line_heading}: {self.command_line}")
        lines.append("")
        lines += [f"{section.heading}: {section.text}" for section in self.sections]
        if self.values:
            lines.append(f"{self.values_heading}:")
            lines += [f"- {v.name} ({v.reliability}): {v.text}" for v in self.values]
        return "\n".join(lines)


def view_of_card(guide: Guide, card: Card) -> CardView:
    """The view of a card in the language of `guide`."""
    heading = SECTION_HEADINGS[guide.language]
    body = [Section(heading["what"], card.what), Section(heading["effect"], card.effect)]
    if card.when is not None:
        body.append(Section(heading["when"], card.when))
    if card.details is not None:
        body.append(Section(heading["details"], card.details))
    body.append(Section(heading["reliability"], guide.label(card.reliability)))
    values = tuple(
        ValueView(item.name, guide.label(item.reliability), item.text) for item in card.values or ()
    )
    command_line = command_line_of(card.key, guide.language) if card.kind == "option" else None
    return CardView(
        True,
        card.title,
        tuple(body),
        heading["values"],
        values,
        command_line_heading=heading["command_line"],
        command_line=command_line or "",
    )


def card_view(language: str, key: str) -> CardView:
    """The view of the card `key` in `language`; any problem becomes a message to the user."""
    try:
        guide = load_guide(language)
        return view_of_card(guide, guide.card(key))
    except GuideError as problem:
        return CardView(
            False,
            _NOT_FOUND_TITLE,
            message=f"There is no explanation to show for {short_text(key)}. {problem}",
        )


def card_words(language: str, key: str) -> str:
    """The one-line words of the card `key` (its first section) in `language`; a missing card
    gives the message that says so, never an error."""
    view = card_view(language, key)
    return view.sections[0].text if view.found else view.message
