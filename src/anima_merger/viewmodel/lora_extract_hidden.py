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
from anima_merger.viewmodel.lora_extract_form import (
    DEFAULT_FORMAT,
    FIXED_METHOD,
    KEEP_PRECISION,
    LoraExtractForm,
)


def hidden_changes(form: LoraExtractForm) -> tuple[str, ...]:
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
    if form.adaln:
        found.append(t("the adaLN modules are extracted too"))
    if form.llm_adapter:
        found.append(t("the llm_adapter modules are extracted too"))
    if form.file_format != DEFAULT_FORMAT:
        found.append(t("LoRA format {format}", format=form.file_format))
    if form.precision != KEEP_PRECISION:
        found.append(t("output precision {precision}", precision=form.precision))
    if form.no_hash:
        found.append(t("no hash of the checkpoints"))
    if form.csv.strip():
        found.append(
            t(
                "a table of the modules is written to {name}",
                name=short_text(Path(form.csv.strip()).name),
            )
        )
    return tuple(found)


def hidden_note(form: LoraExtractForm) -> str:
    """The note for Simple mode, or "" when nothing hidden differs from its default."""
    return hidden_note_text(hidden_changes(form))
