"""Which checkpoints the previews cannot use: those with the Semantic Connector (Anima-3.8B v1.1).

The connector takes the output of a second text encoder, Qwen3.5 4B, at every step of the image;
the generation script loads only the Qwen3 0.6B of the other models, so the image would not be
the one of this model (decision of the user, M5, 2026-12-12: refused, not made anyway). Only the
previews refuse it: merge, bake, analysis and conversion work with it.

A temporary merge has the connector only when its model A has it (`core/safety_checkpoints.py`),
so only model A is looked at.
"""

from pathlib import Path

from anima_merger.core.arch import AnimaModel
from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.messages import message_t
from anima_merger.i18n import N_, t

_PROBLEM = N_(
    "this checkpoint has the Semantic Connector (Anima-3.8B v1.1), which also needs the Qwen3.5 "
    "4B text encoder. The previews of this app do not load it, so the image would not be the one "
    "of this model"
)
_ADVICE = N_(
    "Use a checkpoint such as Anima-3.8B without the connector, or make the image in ComfyUI or "
    "Forge with the extension for Anima-3.8B. Merging, baking, analysing and converting this "
    "file work"
)


class ConnectorNotSupported(AnimaMergerError):
    """The previews cannot use this checkpoint. `reason` is the message without the path, for a
    field that already shows it."""

    def __init__(self, path: Path) -> None:
        super().__init__(message_t(path, _PROBLEM, _ADVICE))
        self.reason = f"{t(_PROBLEM)}. {t(_ADVICE)}"


def refuse_connector(model: AnimaModel) -> None:
    """Raise ConnectorNotSupported when `model` has an opaque group (the Semantic Connector)."""
    if model.profile.opaque_groups:
        raise ConnectorNotSupported(model.path)
