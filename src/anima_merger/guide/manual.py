"""The reference part of the user manual (DOCS/manual), written from the option cards (no Qt).

Each page of the manual has a part written by hand and, between `MANUAL_START` and `MANUAL_END`,
the options of the page as the guide explains them. `tools/manual.py` collects the keys of the
"?" buttons of each page of the real window and writes that part again; a test fails when the
manual no longer matches the cards. Warnings and limits stay in the guide inside the app.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType

from anima_merger.guide.card import Card
from anima_merger.guide.errors import GuideError
from anima_merger.guide.loader import Guide, load_guide
from anima_merger.guide.present import SECTION_HEADINGS, CardView, view_of_card

MANUAL_START = (
    "<!-- generated: the options of the page, from the guide cards; do not edit by hand -->"
)
MANUAL_END = "<!-- end of the generated options -->"
MANUAL_LANGUAGES = ("en", "it")

# The name of each mode of a page that shows the options of more than one command, as the
# window calls it (Analysis: One file / Compare; Preview: the mode bar; Convert and remap).
MODE_TITLES: Mapping[str, Mapping[str, str]] = MappingProxyType(
    {
        "en": MappingProxyType(
            {
                "analyze": "One file",
                "compare": "Compare two checkpoints",
                "convert": "Convert",
                "remap": "Remap",
                "generate": "Image",
                "grid": "Grid",
                "blocks": "Blocks",
                "explore": "Explore",
            }
        ),
        "it": MappingProxyType(
            {
                "analyze": "Un file",
                "compare": "Confronta due checkpoint",
                "convert": "Converti",
                "remap": "Rimappa",
                "generate": "Immagine",
                "grid": "Griglia",
                "blocks": "Blocchi",
                "explore": "Esplora",
            }
        ),
    }
)

_COMMAND_LINE: Mapping[str, str] = MappingProxyType({"en": "Command line", "it": "Riga di comando"})
_SPECIAL = frozenset("\\`*_<>[]#")


class ManualError(GuideError):
    """The manual cannot be written: a page file or a key does not match what is expected."""


def escape_markdown(text: str) -> str:
    """Text of a card as Markdown that shows it as written: the characters Markdown reads are
    escaped and a line break stays a line break (a backslash break, which editors do not strip
    as they strip trailing spaces)."""
    escaped = "".join(f"\\{char}" if char in _SPECIAL else char for char in text)
    return escaped.replace("\n", "\\\n")


def _option_cards(guide: Guide, keys: Sequence[str]) -> tuple[Card, ...]:
    cards: dict[str, Card] = {}
    for key in keys:
        if not guide.has(key):
            raise ManualError(
                f"the page shows the card {key!r}, which the {guide.language!r} guide does not "
                "have. Add the card to the guide texts, or check the key of the '?' button"
            )
        card = guide.card(key)
        if card.kind == "option":
            cards.setdefault(key, card)
    return tuple(cards.values())


def _groups(cards: Sequence[Card]) -> tuple[tuple[str, tuple[Card, ...]], ...]:
    groups: dict[str, list[Card]] = {}
    for card in cards:
        groups.setdefault(card.command, []).append(card)
    return tuple((command, tuple(group)) for command, group in groups.items())


def _card_text(view: CardView, level: str, language: str) -> str:
    lines = [f"{level} {escape_markdown(view.title)}", ""]
    if view.command_line:
        lines += [f"*{_COMMAND_LINE[language]}:* `{view.command_line}`", ""]
    for section in view.sections:
        lines += [f"**{section.heading}.** {escape_markdown(section.text)}", ""]
    if view.values:
        lines += [f"**{view.values_heading}:**", ""]
        lines += [
            f"- **{escape_markdown(item.name)}** ({item.reliability}): {escape_markdown(item.text)}"
            for item in view.values
        ]
        lines.append("")
    return "\n".join(lines)


def _mode_title(language: str, command: str) -> str:
    try:
        return MODE_TITLES[language][command]
    except KeyError:
        raise ManualError(
            f"a page shows the options of {command!r} beside those of another command, and the "
            f"manual has no name for that mode in {language!r}. Add it to MODE_TITLES"
        ) from None


def render_options(guide: Guide, keys: Sequence[str]) -> str:
    """The options among `keys` (the cards of a page, in its order) as Markdown, each once; the
    cards that are not options are left to the guide inside the app. Empty when there is none."""
    language = guide.language
    if language not in SECTION_HEADINGS:
        raise ManualError(f"the manual has no headings for the language {language!r}")
    groups = _groups(_option_cards(guide, keys))
    if len(groups) == 1:
        return "\n".join(_card_text(view_of_card(guide, c), "###", language) for c in groups[0][1])
    parts: list[str] = []
    for command, cards in groups:
        parts.append(f"### {_mode_title(language, command)}\n")
        parts += [_card_text(view_of_card(guide, card), "####", language) for card in cards]
    return "\n".join(parts)


def splice_generated(document: str, generated: str) -> str:
    """`document` with the text between its two markers replaced by `generated`; the rest is
    kept as it is. A document without exactly one pair of markers, in order, is refused."""
    if document.count(MANUAL_START) != 1 or document.count(MANUAL_END) != 1:
        raise ManualError(
            "the page of the manual must hold the two markers of the generated part once each. "
            f"Put {MANUAL_START!r} and {MANUAL_END!r} where the options go"
        )
    head, rest = document.split(MANUAL_START)
    if MANUAL_END not in rest:
        raise ManualError(
            "the markers of the generated part are in the wrong order: put the start marker "
            "before the end marker"
        )
    _old, tail = rest.split(MANUAL_END)
    return f"{head}{MANUAL_START}\n\n{generated.strip()}\n\n{MANUAL_END}{tail}"


def _new_page_text(path: Path, generated: str) -> str | None:
    """The new text of one page file, or None when it has nothing generated to hold."""
    if not path.is_file():
        raise ManualError(
            f"the page {path.name} of the manual is missing in {path.parent}. Create it with a "
            "title and the two markers of the generated part"
        )
    try:
        document = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as problem:
        raise ManualError(f"the page {path} of the manual cannot be read: {problem}") from None
    if not generated and MANUAL_START not in document and MANUAL_END not in document:
        return None
    return splice_generated(document, generated)


def pages_out_of_date(root: Path, keys_by_page: Mapping[str, Sequence[str]]) -> dict[Path, str]:
    """The pages of the manual under `root` (one folder per language, one `<page>.md` per page
    of the window) whose generated part no longer matches the cards, with their new text.
    `keys_by_page` holds the keys of the "?" buttons of each page, in their order."""
    changed: dict[Path, str] = {}
    for language in MANUAL_LANGUAGES:
        guide = load_guide(language)
        for page, keys in keys_by_page.items():
            path = root / language / f"{page}.md"
            new_text = _new_page_text(path, render_options(guide, keys))
            if new_text is not None and new_text != path.read_text(encoding="utf-8"):
                changed[path] = new_text
    return changed
