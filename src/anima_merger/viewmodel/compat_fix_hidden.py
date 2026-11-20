"""The Advanced options that Simple mode hides but that are not at their default (no Qt).

Hiding an option keeps its value, so the command of a Simple-mode page can still carry what was
set in Advanced mode, loaded from a recipe or brought from the Compatibility page (the generation
of each LoRA). The page lists those values in a note, so that nothing hidden changes the command
without being said. Nothing is reset. The two LoRAs, the output and the amount are Simple fields.
"""

from pathlib import Path

from anima_merger.core.io import short_text
from anima_merger.i18n import t
from anima_merger.viewmodel.compat_fix_form import (
    DEFAULT_METADATA,
    DEFAULT_SIDE,
    KEEP_PRECISION,
    CompatFixForm,
)
from anima_merger.viewmodel.hidden_note import hidden_note_text

_PLAIN_CHARS = 40  # a short, printable value is shown as it is; any other one shortened and quoted


def _shown(text: str) -> str:
    return text if len(text) <= _PLAIN_CHARS and text.isprintable() else short_text(text)


def _fix_changes(form: CompatFixForm) -> list[str]:
    found: list[str] = []
    if form.side != DEFAULT_SIDE:
        found.append(t("the {side} side is corrected", side=form.side))
    if form.directions.strip() and form.directions.strip().lower() != "all":
        found.append(
            t("only the {number} strongest directions", number=_shown(form.directions.strip()))
        )
    if form.blocks.strip():
        found.append(t("only the blocks {blocks}", blocks=_shown(form.blocks.strip())))
    return found


def _output_changes(form: CompatFixForm) -> list[str]:
    found: list[str] = []
    if form.precision != KEEP_PRECISION:
        found.append(t("output precision {precision}", precision=form.precision))
    if form.metadata != DEFAULT_METADATA:
        found.append(t("metadata mode {mode}", mode=form.metadata))
    if form.no_hash:
        found.append(t("no hash of the sources"))
    if form.reference_blocks.strip():
        found.append(
            t("the reference is made for {blocks} blocks", blocks=form.reference_blocks.strip())
        )
    if form.fix_blocks.strip():
        found.append(
            t("the LoRA to fix is made for {blocks} blocks", blocks=form.fix_blocks.strip())
        )
    if form.json.strip():
        found.append(
            t(
                "the JSON report is written to {name}",
                name=short_text(Path(form.json.strip()).name),
            )
        )
    return found


def hidden_changes(form: CompatFixForm) -> tuple[str, ...]:
    """Each Advanced option of `form` that is not at its default, in words."""
    return (*_fix_changes(form), *_output_changes(form))


def hidden_note(form: CompatFixForm) -> str:
    """The note for Simple mode, or "" when nothing hidden differs from its default."""
    return hidden_note_text(hidden_changes(form))
