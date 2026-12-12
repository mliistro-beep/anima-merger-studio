"""The light part of the catalogue: its shape and the helpers that need nothing but the standard
library, so `t` works (in English) without pydantic, in the launcher that runs before the venv
exists. Reading the files of another language is in `catalogue.py`, imported only then."""

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import resources
from importlib.resources.abc import Traversable
from string import Formatter
from types import MappingProxyType
from typing import Final

COUNT: Final = "count"  # the placeholder `tn` always fills


def placeholders(text: str) -> frozenset[str]:
    """The names of the `{placeholders}` of a text (str.format style). A text with a stray
    brace raises ValueError."""
    names = set()
    for _literal, field, _spec, _conversion in Formatter().parse(text):
        if field is not None:
            names.add(field.split(".")[0].split("[")[0])
    return frozenset(names)


@dataclass(frozen=True, slots=True)
class PluralText:
    """The translation of a plural text: one form per form of the plural rule."""

    plural: str  # the English plural, to tell apart texts with the same singular
    forms: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Catalogue:
    language: str
    texts: Mapping[str, str]  # English source -> translation
    plurals: Mapping[str, PluralText]  # English singular -> forms


def empty_catalogue(language: str) -> Catalogue:
    return Catalogue(language, MappingProxyType({}), MappingProxyType({}))


def texts_root() -> Traversable:
    return resources.files("anima_merger.i18n") / "texts"
