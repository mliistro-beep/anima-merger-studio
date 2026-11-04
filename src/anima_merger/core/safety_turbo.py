"""Turbo models (distilled): found only by the word in the file name or in the metadata.

A Turbo model has exactly the same keys as base and aesthetic, so nothing in its structure tells
it apart. The only sign this app uses is the word "turbo" (any case) in the file name (not the
folder) or in the metadata (a key or a value). A Turbo model that was renamed and has no such
metadata cannot be recognized, and the messages say so. Reliability: probable.

Known limit, for M1.8: the recipe this app writes into the metadata of its own outputs names the
sources it was made from, so a merge of a Turbo file will be flagged by its recipe key. Excluding
that key belongs to M1.8, when the recipe key exists; until then a metadata hit may be only that.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from anima_merger.core.io import short_text
from anima_merger.core.messages import message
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
    """Where the word was found: the file name, or a metadata key (`in_key`) or its value."""

    source: str  # "file name" or "metadata"
    key: str | None = None  # the metadata key
    in_key: bool = False  # the word is in the key itself, not in its value


def find_turbo(model: LoadedCheckpoint) -> TurboSign | None:
    """The first sign of the word turbo (file name first, then metadata), else None."""
    if _WORD in model.header.path.name.lower():
        return TurboSign("file name")
    for key, value in model.header.metadata.items():
        if _WORD in key.lower():
            return TurboSign("metadata", key, in_key=True)
        if _WORD in value.lower():
            return TurboSign("metadata", key)
    return None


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


def turbo_findings(models: Sequence[LoadedCheckpoint]) -> list[Finding]:
    """A warning for each model flagged as Turbo, and one more if flagged and not are mixed."""
    signs = [find_turbo(m) for m in models]
    findings = [
        warning(
            Code.TURBO,
            message(
                model.header.path,
                f"{_where(sign)}. {_HOW}. {_LIMIT}",
                "Generate with CFG 1 and 8-12 steps with this model, and compare the result "
                "with the original before trusting it",
            ),
            Reliability.PROBABLE,
        )
        for model, sign in zip(models, signs, strict=True)
        if sign is not None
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
