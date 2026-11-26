"""The Advanced values of the Preview form that Simple mode hides but still uses (no Qt).

As on the other pages (`bake_hidden`): hiding a field keeps its value, so the page lists the
values set in Advanced mode, or remembered from an earlier run, in a note. Nothing is reset.
"""

from anima_merger.core.io import short_text
from anima_merger.i18n import t
from anima_merger.viewmodel.hidden_note import hidden_note_text
from anima_merger.viewmodel.preview_form import DEFAULTS, PreviewForm
from anima_merger.viewmodel.preview_formats import CUSTOM

_MAX_VALUE_CHARS = 12  # a value is a few characters: a longer text is cut in the note


def _number(text: str) -> str:
    """A short value as it was typed, cut when it is long (a number is a few characters)."""
    return text.strip()[:_MAX_VALUE_CHARS]


def _size_text(form: PreviewForm) -> str:
    width = _number(form.width) or str(DEFAULTS.width)
    height = _number(form.height) or str(DEFAULTS.height)
    return t("custom size {width} x {height}", width=width, height=height)


def hidden_changes(form: PreviewForm) -> tuple[str, ...]:
    """Each Advanced value of `form` that is not at its default, in words."""
    found: list[str] = []
    if form.prompt_template.strip():
        found.append(t("prompt template {text}", text=short_text(form.prompt_template.strip())))
    if form.negative_template.strip():
        text = short_text(form.negative_template.strip())
        found.append(t("negative template {text}", text=text))
    if form.size_format == CUSTOM:
        found.append(_size_text(form))
    values = (
        (form.steps, t("steps {value}", value=_number(form.steps))),
        (form.cfg, t("CFG {value}", value=_number(form.cfg))),
        (form.sampler, t("sampler {value}", value=_number(form.sampler))),
        (form.flow_shift, t("flow shift {value}", value=_number(form.flow_shift))),
        (form.out, t("image file {path}", path=short_text(form.out.strip()))),
    )
    found += [words for value, words in values if value.strip()]
    if form.no_hash:
        found.append(t("no hashes of the files"))
    return tuple(found)


def hidden_note(form: PreviewForm) -> str:
    """The note for Simple mode, or "" when nothing hidden differs from its default."""
    return hidden_note_text(hidden_changes(form))
