"""The Preview form remembered between runs of the app (no Qt).

The page keeps its form in the window's `QSettings` as one JSON text (decision of the user,
2026-11-21): the checkpoint, the prompts and their templates, the LoRA rows (file, strength,
trigger words), the seed and the values. The image file is not kept: it must be a new file, so
the one of the last run would be refused. What is read back is checked like any outside data
(pydantic, the limits of the form); a text that cannot be trusted gives an empty form.
"""

import json
from dataclasses import replace
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from anima_merger.preview.request import MAX_PROMPT_CHARS
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.preview_form import MAX_PAGE_LORAS, PreviewForm

MEMORY_VERSION: Final = 1
_MAX_PATH_CHARS: Final = 4096
_MAX_VALUE_CHARS: Final = 64

_PathText = Field(default="", max_length=_MAX_PATH_CHARS)
_ValueText = Field(default="", max_length=_MAX_VALUE_CHARS)
_PromptText = Field(default="", max_length=MAX_PROMPT_CHARS)


class _Row(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    path: str = _PathText
    strength: str = _ValueText
    triggers: str = _PromptText


class _Stored(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", strict=True)

    version: int = Field(ge=MEMORY_VERSION, le=MEMORY_VERSION)
    checkpoint: str = _PathText
    prompt: str = _PromptText
    negative: str = _PromptText
    prompt_template: str = _PromptText
    negative_template: str = _PromptText
    loras: tuple[_Row, ...] = Field(default=(), max_length=MAX_PAGE_LORAS)
    seed: str = _ValueText
    size_format: str = Field(default=PreviewForm().size_format, max_length=_MAX_VALUE_CHARS)
    width: str = _ValueText
    height: str = _ValueText
    steps: str = _ValueText
    cfg: str = _ValueText
    sampler: str = _ValueText
    flow_shift: str = _ValueText
    no_hash: bool = False


def forget_output(form: PreviewForm) -> PreviewForm:
    """The form as it is remembered: without the image file."""
    return replace(form, out="")


def form_to_text(form: PreviewForm) -> str | None:
    """The form as the text to keep, or None when a value is past the limits of what is kept (a
    very long prompt, for example): it could not be read back, so the last text that fitted
    stays."""
    values = {**forget_output(form).__dict__, "version": MEMORY_VERSION}
    values.pop("out")
    values.pop("merge")  # a temporary merge lives while the app is open (decision of the user)
    values["loras"] = [
        {"path": row.path, "strength": row.strength, "triggers": row.triggers} for row in form.loras
    ]
    text = json.dumps(values, ensure_ascii=False)
    try:
        _Stored.model_validate_json(text)
    except ValidationError:
        return None
    return text


def form_from_text(text: object) -> PreviewForm:
    """The form saved in `text`, or an empty form when it cannot be trusted."""
    if not isinstance(text, str) or not text:
        return PreviewForm()
    try:
        stored = _Stored.model_validate_json(text)
    except ValidationError:
        return PreviewForm()
    values = stored.model_dump(exclude={"version", "loras"})
    rows = tuple(
        BakeLoraRow(path=r.path, strength=r.strength, triggers=r.triggers) for r in stored.loras
    )
    return PreviewForm(**values, loras=rows)
