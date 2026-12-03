"""The LoRAs handed to the Preview page by the Compatibility and Fix conflict pages (no Qt).

From Compatibility: the two LoRAs of the pair chosen, with the strengths of the check. From Fix
conflict: the reference and the LoRA just written, at strength 1. The Preview page has a file, a
strength and trigger words for each LoRA, so block weights and a generation chosen by hand are
not carried, and `handoff_note` says so (decision of the user, 2026-12-03). `received` gives the
rows the page shows: a file it had keeps its trigger words, even empty (the user's choice), unless
they were still being looked for; a fixed LoRA takes the words of the LoRA before the fix, so that
the two can be compared with the same prompt; the words of any other new file are to be proposed,
as when it is picked by hand. `lost_loras` names what the hand-over would take away.
"""

import os
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import BakeLoraRow, weights_is_default
from anima_merger.viewmodel.compat_fix_form import CompatFixForm
from anima_merger.viewmodel.compat_fix_handoff import check_again_rows


class HandoffSource(StrEnum):
    """The page the LoRAs come from."""

    COMPAT = "compat"
    FIX = "fix"


@dataclass(frozen=True)
class LoraHandoff:
    """The rows sent; `original` is the LoRA before the fix, whose words the last row takes."""

    rows: tuple[BakeLoraRow, ...]
    source: HandoffSource
    original: str = ""


@dataclass(frozen=True)
class ReceivedLoras:
    """The rows the Preview page shows, and the places of those whose words are to be proposed."""

    rows: tuple[BakeLoraRow, ...]
    propose: tuple[int, ...]


def pair_handoff(rows: Sequence[BakeLoraRow], a: int, b: int) -> LoraHandoff | None:
    """The rows `a` and `b` of the check, or None when one is not a row with a file."""
    if not (0 <= a < len(rows) and 0 <= b < len(rows)):
        return None
    pair = (rows[a], rows[b])
    if not all(row.path.strip() for row in pair):
        return None
    return LoraHandoff(pair, HandoffSource.COMPAT)


def fixed_handoff(form: CompatFixForm, written: Path) -> LoraHandoff:
    """The reference and the LoRA a fix wrote: the same two that are checked again."""
    return LoraHandoff(check_again_rows(form, written), HandoffSource.FIX, form.fix.strip())


def _absolute(row: BakeLoraRow) -> str:
    return os.path.abspath(row.path.strip())


def _with_file(rows: Sequence[BakeLoraRow]) -> list[BakeLoraRow]:
    return [row for row in rows if row.path.strip()]


def _known_words(current: Sequence[BakeLoraRow], waiting: Sequence[int]) -> dict[str, str]:
    """The trigger words of each file of the list. The empty field of a row in `waiting` is not
    a choice of the user: its words were still being looked for."""
    words: dict[str, str] = {}
    for index, row in enumerate(current):
        if row.path.strip() and (row.triggers.strip() or index not in waiting):
            words.setdefault(_absolute(row), row.triggers)
    return words


def received(
    current: Sequence[BakeLoraRow], sent: LoraHandoff, waiting: Sequence[int] = ()
) -> ReceivedLoras:
    """What the Preview page, whose list is `current`, shows for the rows `sent`. `waiting` are
    the places of the rows whose trigger words are still being looked for."""
    words = _known_words(current, waiting)
    if sent.original:
        original = os.path.abspath(sent.original)
        if original in words:
            words.setdefault(_absolute(sent.rows[-1]), words[original])
    rows: list[BakeLoraRow] = []
    propose: list[int] = []
    for index, row in enumerate(sent.rows):
        path = _absolute(row)
        if path not in words:
            words[path] = ""  # the same file a second time does not need its words again
            propose.append(index)
        rows.append(BakeLoraRow(path, row.strength.strip(), triggers=words[path]))
    return ReceivedLoras(tuple(rows), tuple(propose))


def lost_loras(current: Sequence[BakeLoraRow], sent: Sequence[BakeLoraRow]) -> tuple[str, ...]:
    """The names of the rows of `current` that `sent` would take away: other files, and a file
    that is there more times than it is sent."""
    here = Counter(_absolute(row) for row in _with_file(current))
    lost = here - Counter(_absolute(row) for row in sent)
    kept = {_absolute(row) for row in sent}
    ordered = sorted(lost, key=lambda path: path in kept)  # other files first
    return tuple(Path(path).name for path in ordered)


def _names(rows: Sequence[BakeLoraRow]) -> str:
    return ", ".join(dict.fromkeys(Path(_absolute(row)).name for row in rows))


def handoff_note(sent: LoraHandoff) -> str:
    """The line the Preview page shows after a hand-over, with what was not carried."""
    if sent.source is HandoffSource.FIX:
        first = t(
            "Filled from the Fix conflict page: the reference and the new LoRA, at strength 1. "
            "Look at the trigger words. Complete the form, then press Start."
        )
    else:
        first = t(
            "Filled from the Compatibility page: the two LoRAs, with the strengths of the check. "
            "Look at the trigger words. Complete the form, then press Start."
        )
    parts = [first]
    weighted = [row for row in sent.rows if not weights_is_default(row.weights)]
    if weighted:
        parts.append(
            t(
                "The block weights of {names} are not carried: the Preview uses the whole LoRA, "
                "so the image does not match the check exactly.",
                names=_names(weighted),
            )
        )
    chosen = [row for row in sent.rows if row.source_blocks.strip()]
    if chosen:
        parts.append(
            t(
                "The generation chosen by hand for {names} is not carried: the Preview reads it "
                "from the file.",
                names=_names(chosen),
            )
        )
    return " ".join(parts)
