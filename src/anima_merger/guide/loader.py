"""Load the explanation texts of a language from the data files of the package.

The texts are TOML files, one per command, in `texts/<language>/<command>.toml`, read with
`importlib.resources` so they work from a wheel too. Each file holds a list of `[[card]]`
tables (see `card.Card`). A language is read and checked as a whole, once.
"""

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from importlib.resources.abc import Traversable
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, ValidationError

from anima_merger.core.io import short_text
from anima_merger.guide.card import Card, Kind, Reliability
from anima_merger.guide.errors import MalformedGuideFile, UnknownGuideKey, UnknownGuideLanguage
from anima_merger.guide.labels import reliability_text

_SUFFIX = ".toml"


class _GuideFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    card: tuple[Card, ...]


@dataclass(frozen=True, slots=True)
class Guide:
    """All the cards of one language, by key, in file order.

    The language is the one of the texts ("it", "en"): there is no fallback to another language,
    the GUI maps its own locale (for example it_IT) to one of them.
    """

    language: str
    cards: Mapping[str, Card]
    _by_command: Mapping[str, tuple[Card, ...]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        cards = MappingProxyType(dict(self.cards))
        groups: dict[str, list[Card]] = {}
        for card in cards.values():
            groups.setdefault(card.command, []).append(card)
        object.__setattr__(self, "cards", cards)
        object.__setattr__(
            self,
            "_by_command",
            MappingProxyType({command: tuple(group) for command, group in groups.items()}),
        )

    def card(self, key: str) -> Card:
        """The card with this key; an unknown key raises `UnknownGuideKey`."""
        try:
            return self.cards[key]
        except KeyError:
            raise UnknownGuideKey(
                f"there is no explanation for {short_text(key)} in language "
                f"{self.language!r}. A key is the command and the long option without the "
                "dashes, for example 'bake.strength': check the spelling"
            ) from None

    def option_card(self, command: str, option: str) -> Card:
        """The card of an option or positional argument of a command, by its name without dashes
        (`option_card("bake", "strength")`); a name with no option card raises `UnknownGuideKey`."""
        card = self.card(f"{command}.{option}")
        if card.kind != "option":
            raise UnknownGuideKey(
                f"{short_text(card.key)} is not an option of {short_text(command)}. Give the "
                "name of the option without the dashes, for example 'strength'"
            )
        return card

    def has(self, key: str) -> bool:
        """Whether a card with this key exists."""
        return key in self.cards

    def card_keys(self) -> tuple[str, ...]:
        """The keys of all the cards, in file order."""
        return tuple(self.cards)

    def commands(self) -> tuple[str, ...]:
        """The commands and the topics (`guide.topics.TOPICS`) that have cards, in file order."""
        return tuple(self._by_command)

    def cards_of(self, command: str, kind: Kind | None = None) -> tuple[Card, ...]:
        """The cards of one command in file order, only of one kind when `kind` is given; empty
        when there are none."""
        group = self._by_command.get(command, ())
        if kind is None:
            return group
        return tuple(card for card in group if card.kind == kind)

    def label(self, reliability: Reliability) -> str:
        """The text that shows a reliability label in the language of this guide."""
        return reliability_text(self.language, reliability)


def _texts_root() -> Traversable:
    return resources.files("anima_merger.guide") / "texts"


def _language_names(root: Traversable) -> tuple[str, ...]:
    if not root.is_dir():
        return ()
    return tuple(sorted(item.name for item in root.iterdir() if item.is_dir()))


def available_languages() -> tuple[str, ...]:
    """The languages the app has explanation texts for, sorted."""
    return _language_names(_texts_root())


def _card_name(loc: tuple[int | str, ...], data: Mapping[str, object]) -> str:
    """How an error names its card: the key when the file has one, else the position (from 1)."""
    if len(loc) < 2 or loc[0] != "card" or not isinstance(loc[1], int):
        return ""
    cards = data.get("card")
    entry = cards[loc[1]] if isinstance(cards, list) and loc[1] < len(cards) else None
    key = entry.get("key") if isinstance(entry, dict) else None
    return f"card {key!r}" if isinstance(key, str) else f"card #{loc[1] + 1}"


def _describe(problem: ValidationError, data: Mapping[str, object]) -> str:
    parts = []
    for error in problem.errors(include_url=False):
        loc = error["loc"]
        name = _card_name(loc, data)
        field_path = ".".join(str(part) for part in loc[2:] if not isinstance(part, int))
        where = " ".join(part for part in (name, field_path) if part) or ".".join(map(str, loc))
        parts.append(f"{where}: {error['msg']}")
    return "; ".join(parts)


def _read_file(path: Traversable, label: str) -> tuple[Card, ...]:
    command = path.name.removesuffix(_SUFFIX)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as problem:
        raise MalformedGuideFile(
            f"the guide file {label} cannot be read ({problem.strerror or problem}). Restore it "
            "from the app files or reinstall the app"
        ) from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as problem:
        raise MalformedGuideFile(
            f"the guide file {label} is not valid TOML text ({problem}). Restore it from the "
            "app files or reinstall the app"
        ) from None
    try:
        cards = _GuideFile.model_validate(data).card
    except ValidationError as problem:
        raise MalformedGuideFile(
            f"the guide file {label} does not follow the card format "
            f"({_describe(problem, data)}). Fix the fields it names, or restore the file"
        ) from None
    if not cards:
        raise MalformedGuideFile(f"the guide file {label} has no card. Add one or remove the file")
    for card in cards:
        if card.command != command:
            raise MalformedGuideFile(
                f"the guide file {label} holds the card {card.key!r}, which belongs to "
                f"{card.command!r}. Move it to {card.command}{_SUFFIX} or fix its key"
            )
    return cards


def read_guide(root: Traversable, language: str) -> Guide:
    """Read and check every file of `root/<language>`.

    `root` must be a trusted folder: the package's own texts, or a folder a test made. Nothing
    here defends against hostile files, only against damaged ones.
    """
    languages = _language_names(root)
    if not languages:
        raise UnknownGuideLanguage(
            "the app has no explanation texts at all (the texts folder is missing or empty). "
            "Reinstall the app"
        )
    if language not in languages:
        raise UnknownGuideLanguage(
            f"there are no explanation texts for the language {short_text(language)}. "
            f"Choose one of: {', '.join(languages)}"
        )
    cards: dict[str, Card] = {}
    files = sorted(
        (item for item in (root / language).iterdir() if item.name.endswith(_SUFFIX)),
        key=lambda item: item.name,
    )
    for path in files:
        for card in _read_file(path, f"{language}/{path.name}"):
            if card.key in cards:
                raise MalformedGuideFile(
                    f"the card {card.key!r} appears twice in the guide of {language!r} "
                    f"(file {language}/{path.name}). Remove one of them"
                )
            cards[card.key] = card
    return Guide(language, cards)


@cache
def load_guide(language: str) -> Guide:
    """The guide of a language from the package data; read once, the result is immutable."""
    return read_guide(_texts_root(), language)
