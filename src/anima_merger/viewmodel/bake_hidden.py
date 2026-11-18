"""The Advanced options that Simple mode hides but that are not at their default (no Qt).

Hiding an option keeps its value, so the command of a Simple-mode page can still carry what was
set in Advanced mode or loaded from a recipe. The page lists those values in a note, so that
nothing hidden changes the command without being said. Nothing is reset.
"""

from anima_merger.core.io import short_text
from anima_merger.i18n import t
from anima_merger.viewmodel.bake_form import KEEP_PRECISION, BakeForm
from anima_merger.viewmodel.hidden_note import hidden_note_text
from anima_merger.viewmodel.lora_row_checks import hidden_row_changes


def hidden_changes(form: BakeForm) -> tuple[str, ...]:
    """Each Advanced option of `form` that is not at its default, in words."""
    found = hidden_row_changes(form.loras)
    if form.precision != KEEP_PRECISION:
        found.append(t("output precision {precision}", precision=form.precision))
    if form.keep_prefix:
        found.append(t("keep the key prefix of the checkpoint"))
    if form.no_hash:
        found.append(t("no hashes of the sources"))
    if form.te_dir.strip():
        found.append(t("text encoder folder {folder}", folder=short_text(form.te_dir.strip())))
    return tuple(found)


def hidden_note(form: BakeForm) -> str:
    """The note for Simple mode, or "" when nothing hidden differs from its default."""
    return hidden_note_text(hidden_changes(form))
