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

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from anima_merger.core.io import short_text
from anima_merger.core.lora_format import IdentifiedLora
from anima_merger.core.messages import message
from anima_merger.core.recipe import MAX_RECIPE_CHARS, RECIPE_KEY, RecipeError, parse_any_recipe
from anima_merger.core.safety_types import (
    Code,
    Finding,
    LoadedCheckpoint,
    Reliability,
    warning,
)
from anima_merger.core.turbo_sign import (
    LORA_LIMIT,
    LORA_METADATA_KEYS,
    LORA_NATURE,
    has_turbo_word,
)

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


def _name_or_metadata_sign(name: str, metadata: Mapping[str, str]) -> TurboSign | None:
    """The word in a file name, else in a metadata key or value (this app's recipe is skipped)."""
    if has_turbo_word(name):
        return TurboSign("file name")
    for key, value in metadata.items():
        if key == RECIPE_KEY:
            continue
        if has_turbo_word(key):
            return TurboSign("metadata", key, in_key=True)
        if has_turbo_word(value):
            return TurboSign("metadata", key)
    return None


def find_turbo(model: LoadedCheckpoint) -> TurboSign | None:
    """The first sign of the word turbo (file name, metadata, then the recipe), else None."""
    sign = _name_or_metadata_sign(model.header.path.name, model.header.metadata)
    return sign or _recipe_sign(model.header.metadata.get(RECIPE_KEY))


def _recipe_sign(text: str | None) -> TurboSign | None:
    if text is None:
        return None
    try:
        recipe = parse_any_recipe(text)
    except RecipeError:
        found = has_turbo_word(text[:MAX_RECIPE_CHARS])
        return TurboSign("recipe", unreadable=True) if found else None
    names = tuple(name for _, name in recipe.source_labels() if has_turbo_word(name))
    return TurboSign("recipe", sources=names) if names else None


def _where(sign: TurboSign, noun: str = "model") -> str:
    if sign.key is None:
        return f"this looks like a Turbo {noun}: the word 'turbo' is in its file name"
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


def turbo_sign_of(file_name: str, metadata: Mapping[str, str]) -> TurboSign | None:
    """The word in the file name of a LoRA, else in the value of one of the few metadata keys
    named in `LORA_METADATA_KEYS` (never in the other keys: see `core.turbo_sign`)."""
    if has_turbo_word(file_name):
        return TurboSign("file name")
    for key in LORA_METADATA_KEYS:
        if has_turbo_word(metadata.get(key, "")):
            return TurboSign("metadata", key)
    return None


def lora_turbo_sign(lora: IdentifiedLora) -> TurboSign | None:
    """The Turbo sign of an identified LoRA (see `turbo_sign_of`)."""
    return turbo_sign_of(lora.parsed.path.name, lora.parsed.metadata)


def _lora_where(sign: TurboSign) -> str:
    if sign.key is None:
        return "this looks like a Turbo LoRA: the word 'turbo' is in its file name"
    return (
        "the metadata of this LoRA mentions Turbo: the word 'turbo' is in the value of the "
        f"metadata key {short_text(sign.key)}, so this looks like a Turbo LoRA"
    )


def lora_turbo_findings(lora: IdentifiedLora) -> list[Finding]:
    """A warning when the file name of the LoRA, or one of the metadata keys of
    `LORA_METADATA_KEYS`, has the word turbo.

    Probable, never certain: the word is the only sign (see the module text), and a renamed
    LoRA without it is not recognized, which the message says.
    """
    sign = lora_turbo_sign(lora)
    if sign is None:
        return []
    return [
        warning(
            Code.TURBO_LORA,
            message(
                lora.parsed.path,
                f"{_lora_where(sign)}. {LORA_NATURE}. {LORA_LIMIT}",
                "Generate a test with and without the LoRA, with the settings you use for the "
                "base model and with CFG 1 and 8-12 steps, and compare before trusting it",
            ),
            Reliability.PROBABLE,
        )
    ]
