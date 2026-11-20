"""The hand-over between the Compatibility page and the Fix conflict page (no Qt).

From Compatibility: the `fix_conflict` suggestion names the LoRA to fix (`lora`) and the one that
stays (`other`); `fix_pair` takes their files and the generation each row was given (as the ready
line of the command does, `cli_compat_advice._fix_command`). The strengths and block weights of
the check are not carried: the fix works on the two LoRAs as they are, at strength 1, and
`handoff_note` says so. `apply_pair` fills the two files of the form (a generation the page cannot
show becomes Automatic) and keeps every other choice;
`replaced_files` names the files the form had that the hand-over would take away, so that the
window can ask first.

Back to Compatibility: `check_again_rows` are the reference and the new LoRA, each with the
generation of the form, so that the pair can be measured again (decision of the user, 2026-11-20).
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from anima_merger.core.arch import GENERATIONS
from anima_merger.core.compat_types import Suggestion
from anima_merger.core.io import short_text
from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_form import AUTOMATIC, CompatFixForm

_FIX_KIND = "fix_conflict"


@dataclass(frozen=True)
class FixPair:
    """The two files of a fix as the Compatibility page had them, with their generations."""

    reference: str
    reference_blocks: str
    fix: str
    fix_blocks: str


def _row(rows: Sequence[BakeLoraRow], index: int) -> BakeLoraRow | None:
    if not 0 <= index < len(rows) or not rows[index].path.strip():
        return None
    return rows[index]


def fix_pair(rows: Sequence[BakeLoraRow], suggestion: Suggestion) -> FixPair | None:
    """The pair of a `fix_conflict` suggestion over the `rows` measured, or None for another
    suggestion or one whose LoRAs are not two rows with a file."""
    if suggestion.kind != _FIX_KIND or suggestion.lora == suggestion.other:
        return None
    keep, fix = _row(rows, suggestion.other), _row(rows, suggestion.lora)
    if keep is None or fix is None:
        return None
    return FixPair(
        os.path.abspath(keep.path.strip()),
        keep.source_blocks.strip(),
        os.path.abspath(fix.path.strip()),
        fix.source_blocks.strip(),
    )


def _known_generation(text: str) -> str:
    """A generation the list of the page has, else Automatic: the list cannot show any other
    value, and keeping the one it had before would say something the hand-over did not mean."""
    return text if text in {str(blocks) for blocks in GENERATIONS} else AUTOMATIC


def apply_pair(form: CompatFixForm, pair: FixPair) -> CompatFixForm:
    """`form` with the two LoRAs of `pair`; the output, the amount and every option stay."""
    return replace(
        form,
        reference=pair.reference,
        reference_blocks=_known_generation(pair.reference_blocks),
        fix=pair.fix,
        fix_blocks=_known_generation(pair.fix_blocks),
    )


def _absolute(text: str) -> str | None:
    stripped = text.strip()
    return os.path.abspath(stripped) if stripped else None


def replaced_files(form: CompatFixForm, pair: FixPair) -> tuple[str, ...]:
    """The names of the files of `form` that the hand-over would put another file in place of
    (an empty field, or the same file in the same field, is not counted)."""
    found: list[str] = []
    for current, sent in ((form.reference, pair.reference), (form.fix, pair.fix)):
        path = _absolute(current)
        if path is not None and path != os.path.abspath(sent):
            found.append(Path(path).name)
    return tuple(found)


def handoff_note(pair: FixPair) -> str:
    """The line the Fix conflict page shows after a hand-over."""
    return t(
        "Filled from the Compatibility page: {fix} is fixed against {reference}. The strengths "
        "and block weights of the check are not carried: the fix works on the two LoRAs at "
        "strength 1. Choose the output file, then Check or Start.",
        fix=short_text(Path(pair.fix).name),
        reference=short_text(Path(pair.reference).name),
    )


def check_again_rows(form: CompatFixForm, written: Path) -> tuple[BakeLoraRow, BakeLoraRow]:
    """The rows to measure again on the Compatibility page: the reference and the new LoRA."""
    return (
        BakeLoraRow(form.reference.strip(), source_blocks=form.reference_blocks.strip()),
        BakeLoraRow(str(written), source_blocks=form.fix_blocks.strip()),
    )
