"""The catalogue of one language: the translations of the English source texts.

Texts are data: `texts/<language>/<domain>.toml`, read with `importlib.resources` so they work
from a wheel too. A file holds `[[text]]` tables (`source`, `text`) and `[[plural]]` tables
(`source`, `plural`, `forms`). A language is read and checked as a whole, once. Nothing here
defends against hostile files, only against damaged ones.
"""

import tomllib
from importlib.resources.abc import Traversable
from types import MappingProxyType

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from anima_merger.i18n.errors import MalformedCatalogue, UnknownLanguage
from anima_merger.i18n.model import COUNT, Catalogue, PluralText, placeholders

_SUFFIX = ".toml"


class _TextEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1)
    text: str = Field(min_length=1)


class _PluralEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    source: str = Field(min_length=1)
    plural: str = Field(min_length=1)
    forms: tuple[str, ...] = Field(min_length=1)


class _CatalogueFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: tuple[_TextEntry, ...] = ()
    plural: tuple[_PluralEntry, ...] = ()


def _names(label: str, text: str) -> frozenset[str]:
    try:
        return placeholders(text)
    except ValueError as problem:
        raise MalformedCatalogue(
            f"the text file {label} has a text with a stray brace ({problem}): {text!r}. "
            "Write a brace as {{ or }}, or fix the placeholder"
        ) from None


def _check_same(label: str, source: str, text: str) -> None:
    wanted, found = _names(label, source), _names(label, text)
    if wanted != found:
        raise MalformedCatalogue(
            f"the text file {label} changes the placeholders of {source!r}: the source has "
            f"{sorted(wanted)} and the translation {sorted(found)}. Keep the same names in "
            "braces, unchanged"
        )


def _check_within(label: str, source: str, text: str, allowed: frozenset[str]) -> None:
    unknown = _names(label, text) - allowed
    if unknown:
        raise MalformedCatalogue(
            f"the text file {label} uses the placeholders {sorted(unknown)} in a form of "
            f"{source!r}, which the source does not have. Use only {sorted(allowed)}"
        )


def _read_file(path: Traversable, label: str) -> _CatalogueFile:
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except OSError as problem:
        raise MalformedCatalogue(
            f"the text file {label} cannot be read ({problem.strerror or problem}). Restore it "
            "from the app files or reinstall the app"
        ) from None
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as problem:
        raise MalformedCatalogue(
            f"the text file {label} is not valid TOML text ({problem}). Restore it from the "
            "app files or reinstall the app"
        ) from None
    try:
        return _CatalogueFile.model_validate(data)
    except ValidationError as problem:
        where = "; ".join(
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in problem.errors(include_url=False)
        )
        raise MalformedCatalogue(
            f"the text file {label} does not follow the format ({where}). Fix the fields it "
            "names, or restore the file"
        ) from None


def read_catalogue(root: Traversable, language: str, plural_forms: int) -> Catalogue:
    """Read and check every file of `root/<language>`; `plural_forms` is the number of forms
    the plural rule of the language has."""
    folder = root / language
    try:
        if not folder.is_dir():
            raise UnknownLanguage(
                f"the app has no interface texts for the language {language!r}. Choose another "
                "language, or reinstall the app if it should have them"
            )
        files = sorted(
            (item for item in folder.iterdir() if item.name.endswith(_SUFFIX)),
            key=lambda item: item.name,
        )
    except OSError as problem:
        raise MalformedCatalogue(
            f"the text folder {language}/ cannot be read ({problem.strerror or problem}). "
            "Restore it from the app files or reinstall the app"
        ) from None
    texts: dict[str, str] = {}
    plurals: dict[str, PluralText] = {}
    for path in files:
        label = f"{language}/{path.name}"
        content = _read_file(path, label)
        for entry in content.text:
            _check_same(label, entry.source, entry.text)
            _add_once(texts, entry.source, entry.text, label)
        for item in content.plural:
            plurals_entry = _plural_text(label, item, plural_forms)
            _add_once(plurals, item.source, plurals_entry, label)
    return Catalogue(language, MappingProxyType(texts), MappingProxyType(plurals))


def _plural_text(label: str, item: _PluralEntry, plural_forms: int) -> PluralText:
    if len(item.forms) != plural_forms:
        raise MalformedCatalogue(
            f"the text file {label} gives {len(item.forms)} forms for {item.source!r}, and the "
            f"language has {plural_forms}. Give exactly {plural_forms} forms"
        )
    allowed = frozenset({COUNT}) | _names(label, item.source) | _names(label, item.plural)
    for form in item.forms:
        _check_within(label, item.source, form, allowed)
    return PluralText(item.plural, item.forms)


def _add_once[T](target: dict[str, T], source: str, value: T, label: str) -> None:
    if source in target:
        raise MalformedCatalogue(
            f"the text {source!r} appears twice in the texts of the language (second one in "
            f"{label}). Remove one of them"
        )
    target[source] = value
