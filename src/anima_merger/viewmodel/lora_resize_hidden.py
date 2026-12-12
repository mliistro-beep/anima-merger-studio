"""The Advanced options that Simple mode hides but that are not at their default (no Qt).

Hiding an option keeps its value, so the command of a Simple-mode page can still carry what was
set in Advanced mode or loaded from a recipe. The page lists those values in a note, so that
nothing hidden changes the command without being said. Nothing is reset. A rank method and its
number count only with a method that is not fixed (with fixed they are not sent); the rank itself
is a Simple field.
"""

from pathlib import Path

from anima_merger.core.io import short_text
from anima_merger.i18n import t
from anima_merger.viewmodel.hidden_note import hidden_note_text
from anima_merger.viewmodel.lora_resize_form import (
    DEFAULT_FORMAT,
    DEFAULT_METADATA,
    FIXED_METHOD,
    KEEP_PRECISION,
    LoraResizeForm,
)


def hidden_changes(form: LoraResizeForm) -> tuple[str, ...]:
    """Each Advanced option of `form` that is not at its default, in words."""
    found: list[str] = []
    if form.rank_method != FIXED_METHOD:
        found.append(
            t(
                "rank method {method} with the number {number}",
                method=form.rank_method,
                number=form.rank_param.strip() or "?",
            )
        )
    if form.source_blocks.strip():
        found.append(
            t(
                "the generation the LoRA is made for: {blocks} blocks",
                blocks=form.source_blocks.strip(),
            )
        )
    if form.no_te:
        found.append(t("the text encoder part is left out"))
    if form.metadata != DEFAULT_METADATA:
        found.append(t("metadata mode {mode}", mode=form.metadata))
    if form.file_format != DEFAULT_FORMAT:
        found.append(t("LoRA format {format}", format=form.file_format))
    if form.precision != KEEP_PRECISION:
        found.append(t("output precision {precision}", precision=form.precision))
    if form.no_hash:
        found.append(t("no hash of the source"))
    if form.csv.strip():
        found.append(
            t(
                "a table of the modules is written to {name}",
                name=short_text(Path(form.csv.strip()).name),
            )
        )
    return tuple(found)


def hidden_note(form: LoraResizeForm) -> str:
    """The note for Simple mode, or "" when nothing hidden differs from its default."""
    return hidden_note_text(hidden_changes(form))
