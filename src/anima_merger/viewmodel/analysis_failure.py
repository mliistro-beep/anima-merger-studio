"""What the Analysis page says when a read, a comparison or a save fails (no Qt).

The same advice as the command line (`cli_run.failure_text`, `cli_compare`), in the language of the
window: a header error gets the hint about .safetensors files unless it says what to do itself, a
damaged tensor in a comparison gets the advice to analyze the files one by one, an error of the
system names the file and what to check. Any other failure is one plain sentence that names what
it stopped; its technical text is never shown. The messages of the core stay in English.
"""

from typing import Literal

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import SafetensorsHeaderError
from anima_merger.core.io_tensor_data import TensorReadError, TensorValueTooLarge
from anima_merger.i18n import N_, t
from anima_merger.viewmodel.form_checks import capital

FailureContext = Literal["analysis", "comparison", "compatibility", "saving"]

_HEADER_HINT = N_(
    "Only .safetensors files are read; .ckpt, .pt and .bin files are never loaded (use the "
    ".safetensors version of the model)."
)
_DAMAGED_ADVICE = N_("Analyze each file in the One file mode to find every damaged tensor.")
_UNEXPECTED = {
    "analysis": N_(
        "Something unexpected stopped the analysis. Try again; if it happens again, report it."
    ),
    "comparison": N_(
        "Something unexpected stopped the comparison. Try again; if it happens again, report it."
    ),
    "compatibility": N_(
        "Something unexpected stopped the compatibility check. Try again; if it happens again, "
        "report it."
    ),
    "saving": N_(
        "Something unexpected stopped the saving. Try again; if it happens again, report it."
    ),
}


def failure_text(error: object, context: FailureContext) -> str:
    """The sentence for `error`, raised by the analysis, the comparison or the saving."""
    if isinstance(error, SafetensorsHeaderError):
        return _header_text(error, context)
    if isinstance(error, AnimaMergerError):
        return capital(str(error))
    if isinstance(error, OSError):
        return _system_text(error)
    return t(_UNEXPECTED[context])


def _header_text(error: SafetensorsHeaderError, context: FailureContext) -> str:
    message = capital(str(error).rstrip("."))
    damaged = isinstance(error, TensorReadError) and not isinstance(error, TensorValueTooLarge)
    if damaged and context == "comparison":
        return f"{message}. {t(_DAMAGED_ADVICE)}"
    if error.own_advice:
        return message
    return f"{message}. {t(_HEADER_HINT)}"


def _system_text(error: OSError) -> str:
    name = t("A file") if error.filename is None else repr(str(error.filename))
    if isinstance(error, FileNotFoundError):
        return t("{name} was not found. Check the path and the spelling of the name.", name=name)
    if isinstance(error, PermissionError):
        return t(
            "{name} cannot be opened: permission denied. Check who may read it (and write the "
            "folder), or choose another file.",
            name=name,
        )
    if isinstance(error, IsADirectoryError):
        return t("{name} is a folder, not a file. Give the path of a file.", name=name)
    reason = error.strerror or str(error)
    return t("{name}: {reason}. Check the file and the disk.", name=name, reason=reason)
