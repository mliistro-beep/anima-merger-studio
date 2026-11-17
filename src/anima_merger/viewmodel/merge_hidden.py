"""The Advanced options that Simple mode hides but that are not at their default (no Qt).

Hiding an option keeps its value, so the command of a Simple-mode page can still carry what was
set in Advanced mode or loaded from a recipe. The page lists those values in a note, so that
nothing hidden changes the command without being said. Nothing is reset.
"""

from anima_merger.cli_merge_usage import preset_ignores_low
from anima_merger.core.weights_presets import PRESETS
from anima_merger.viewmodel.merge_form import (
    DEFAULT_NEW_BLOCKS,
    KEEP_PRECISION,
    MergeForm,
    WeightsSource,
)

_NOTE = (
    "Set in Advanced mode and still in use, though hidden now: {items}. They are not changed. "
    "Switch to Advanced mode to see or change them."
)


def _weights_item(form: MergeForm) -> str:
    if form.source is WeightsSource.RANDOM:
        seed = form.seed.strip()
        bounds = f", from {form.low.strip() or 'default'} to {form.high.strip() or 'default'}"
        return f"random weights ({'seed ' + seed if seed else 'no seed yet'}{bounds})"
    return f"weights that are not a preset ({form.weights_text.strip() or 'none typed yet'})"


def _low_counts(form: MergeForm) -> bool:
    """Whether the lower value is written to the command: with a preset that uses it."""
    name = form.preset.strip()
    if form.source is not WeightsSource.PRESET or not name or not form.low.strip():
        return False
    return not (name in PRESETS and preset_ignores_low(PRESETS[name]))


def hidden_changes(form: MergeForm) -> tuple[str, ...]:
    """Each Advanced option of `form` that is not at its default, in words."""
    found: list[str] = []
    if form.source is not WeightsSource.PRESET:
        found.append(_weights_item(form))
    if _low_counts(form):
        found.append(f"lower value {form.low.strip()}")
    if form.precision != KEEP_PRECISION:
        found.append(f"output precision {form.precision}")
    if form.keep_prefix:
        found.append("keep the key prefix of A")
    if form.new_blocks != DEFAULT_NEW_BLOCKS:
        found.append(f"new blocks: {form.new_blocks}")
    if form.no_hash:
        found.append("no hashes of the sources")
    return tuple(found)


def hidden_note(form: MergeForm) -> str:
    """The note for Simple mode, or "" when nothing hidden differs from its default."""
    found = hidden_changes(form)
    return _NOTE.format(items="; ".join(found)) if found else ""
