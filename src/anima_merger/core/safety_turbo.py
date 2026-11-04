"""Turbo models (distilled): found only by the word in the file name or in the metadata.

A Turbo model has exactly the same keys as base and aesthetic, so nothing in its structure tells
it apart. The only sign this app uses is the word "turbo" (any case) in the file name (not the
folder) or in the metadata (a key or a value). A Turbo model that was renamed and has no such
metadata cannot be recognized, and the messages say so. Reliability: probable.

The recipe this app writes into its own outputs (`core.recipe`) names the sources it was made
from, so its key is never scanned as plain metadata. It is read instead: when a source file name
holds the word, the output is reported as made from a Turbo source (a derived message, never "this
is Turbo"). A recipe that cannot be read (damaged, too big, or from a newer version) is not
ignored: the first `MAX_RECIPE_CHARS` characters of its text are searched for the word, and a hit
gives the same derived message with the note that the recipe could not be read.

Derivation is one level deep: the recipe lists the files the output was made from, not what those
files were made from, so a merge of a merge of a Turbo is not traced (and a renamed copy of a
Turbo source is not recognized either).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from anima_merger.core.io import short_text
from anima_merger.core.messages import message
from anima_merger.core.recipe import MAX_RECIPE_CHARS, RECIPE_KEY, RecipeError, parse_recipe
from anima_merger.core.safety_types import (
    Code,
    Finding,
    LoadedCheckpoint,
    Reliability,
    warning,
)

_WORD: Final = "turbo"
_LIMIT = (
    "A Turbo model that was renamed and has no such metadata cannot be recognized, because it "
    "has the same keys as base and aesthetic"
)
_HOW = "Turbo models are distilled: generate with CFG 1 and 8-12 steps"


@dataclass(frozen=True)
class TurboSign:
    """Where the word was found: the file name, a metadata key (`in_key`) or its value, or the
    source names of the recipe (`sources`)."""

    source: str  # "file name", "metadata" or "recipe"
    key: str | None = None  # the metadata key
    in_key: bool = False  # the word is in the key itself, not in its value
    sources: tuple[str, ...] = ()  # file names of the recipe's sources that hold the word
    unreadable: bool = False  # the recipe could not be read; the word is somewhere in its text


def find_turbo(model: LoadedCheckpoint) -> TurboSign | None:
    """The first sign of the word turbo (file name, metadata, then the recipe), else None."""
    if _WORD in model.header.path.name.lower():
        return TurboSign("file name")
    for key, value in model.header.metadata.items():
        if key == RECIPE_KEY:
            continue
        if _WORD in key.lower():
            return TurboSign("metadata", key, in_key=True)
        if _WORD in value.lower():
            return TurboSign("metadata", key)
    return _recipe_sign(model.header.metadata.get(RECIPE_KEY))


def _recipe_sign(text: str | None) -> TurboSign | None:
    if text is None:
        return None
    try:
        recipe = parse_recipe(text)
    except RecipeError:
        found = _WORD in text[:MAX_RECIPE_CHARS].lower()
        return TurboSign("recipe", unreadable=True) if found else None
    names = tuple(s.file_name for s in recipe.sources if _WORD in s.file_name.lower())
    return TurboSign("recipe", sources=names) if names else None


def _where(sign: TurboSign) -> str:
    if sign.key is None:
        return "this looks like a Turbo model: the word 'turbo' is in its file name"
    where = f"the metadata key {short_text(sign.key)}"
    if not sign.in_key:
        where = f"the value of {where}"
    return (
        f"the metadata of this file mentions Turbo: the word 'turbo' is in {where} (a model "
        "that is a mix of Turbo and other models may carry the word too, so this may not be "
        "a pure Turbo)"
    )


def _finding(model: LoadedCheckpoint, sign: TurboSign) -> Finding:
    if sign.source == "recipe":
        listing = (
            "its recipe could not be read by this version, but its text mentions Turbo"
            if sign.unreadable
            else "its recipe lists " + ", ".join(short_text(name) for name in sign.sources)
        )
        return warning(
            Code.TURBO_DERIVED,
            message(
                model.header.path,
                f"this model was made from a Turbo source: {listing}. The "
                f"result is a mix, not necessarily a Turbo, so the usual settings may not fit: "
                f"{_HOW}. {_LIMIT}",
                "Generate a test with CFG 1 and 8-12 steps, then with the settings of the base "
                "model, and compare the results before trusting it",
            ),
            Reliability.PROBABLE,
        )
    return warning(
        Code.TURBO,
        message(
            model.header.path,
            f"{_where(sign)}. {_HOW}. {_LIMIT}",
            "Generate with CFG 1 and 8-12 steps with this model, and compare the result "
            "with the original before trusting it",
        ),
        Reliability.PROBABLE,
    )


def turbo_findings(models: Sequence[LoadedCheckpoint]) -> list[Finding]:
    """A warning for each model flagged as Turbo, and one more if flagged and not are mixed."""
    signs = [find_turbo(m) for m in models]
    findings = [
        _finding(model, sign) for model, sign in zip(models, signs, strict=True) if sign is not None
    ]
    plain = [m for m, sign in zip(models, signs, strict=True) if sign is None]
    if findings and plain:
        names = ", ".join(repr(m.header.path.name) for m in plain)
        findings.append(
            warning(
                Code.TURBO_MIXED,
                message(
                    plain[0].header.path,
                    f"a Turbo model is mixed with {names}, which is not flagged as Turbo "
                    "(it may still be a renamed Turbo, which cannot be recognized). The mix "
                    "is not a Turbo and not a base model, so the usual settings may not fit: "
                    f"{_HOW}, base models use more",
                    "Generate a test with CFG 1 and 8-12 steps, then with the settings of the "
                    "base model, and keep the originals until you are sure",
                ),
                Reliability.PROBABLE,
            )
        )
    return findings
