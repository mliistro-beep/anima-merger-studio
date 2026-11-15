"""The text encoder and the VAE of `generate`: linked, and as they were when they were checked.

The check is the one `models` shows (`model_state`: the size and the modification time of the
file against the link); the content is not hashed again, which would read 1.4 GB for every image.
A problem says which `models` command to run.
"""

from dataclasses import dataclass
from pathlib import Path

from anima_merger.cli_format import safe_text
from anima_merger.cli_models_format import link_command
from anima_merger.runtime import model_catalog
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import ModelState, file_facts, model_state
from anima_merger.runtime.settings import MODEL_SUFFIX, Settings

TEXT_ENCODER_KEY = "text_encoder"
VAE_KEY = "vae"


@dataclass(frozen=True)
class ModelStatus:
    """A model the image needs: its state, and the linked file (None when not linked)."""

    model: CatalogModel
    state: ModelState
    path: Path | None


def _model(key: str) -> CatalogModel:
    return next(model for model in model_catalog.CATALOG if model.key == key)


def model_status(settings: Settings, key: str) -> ModelStatus:
    """The state of the catalog model `key` according to the settings and the file on disk."""
    model = _model(key)
    link = settings.linked_model(key)
    facts = None if link is None else file_facts(link.path)
    return ModelStatus(model, model_state(model, link, facts), None if link is None else link.path)


def model_statuses(settings: Settings) -> tuple[ModelStatus, ModelStatus]:
    """The text encoder and the VAE, in this order."""
    return model_status(settings, TEXT_ENCODER_KEY), model_status(settings, VAE_KEY)


def _link_or_download(model: CatalogModel) -> str:
    return (
        f"'{link_command(model, None)}' links your copy, "
        f"'anima-merger models download {model.key}' downloads it"
    )


def _suffix_problem(status: ModelStatus) -> str | None:
    """sd-scripts loads a file that does not end in lowercase `.safetensors` as a pickle."""
    path = status.path
    if path is None or path.suffix == MODEL_SUFFIX:
        return None
    return (
        f"{status.model.label} ({safe_text(str(path))}) must be a file whose name ends in "
        f"{MODEL_SUFFIX}, in lowercase, because any other name may be read as an unsafe format. "
        f"Rename the file to end in {MODEL_SUFFIX} and link it again with "
        f"'{link_command(status.model, None)}'"
    )


def model_problem(status: ModelStatus) -> str | None:
    """What is wrong with the model and what to do, or None when it is ready."""
    model = status.model
    shown = "" if status.path is None else safe_text(str(status.path))
    if status.state is ModelState.READY:
        return _suffix_problem(status)
    if status.state is ModelState.MISSING:
        return f"{model.label} is not linked. Run one: {_link_or_download(model)}"
    if status.state is ModelState.FILE_GONE:
        return (
            f"{model.label} is linked but the file is gone ({shown}). "
            f"Put it back, or run one: {_link_or_download(model)}"
        )
    return (
        f"{model.label} ({shown}) changed since it was checked, so it is not trusted. Run "
        f"'anima-merger models verify' to check it again; if it is refused, run one: "
        f"{_link_or_download(model)}"
    )


def status_line(status: ModelStatus) -> str:
    """One line for the summary: the model and where it is, or why it cannot be used."""
    problem = model_problem(status)
    label = status.model.label
    if problem is not None:
        return f"{label}: not ready (see below)"
    return f"{label}: {safe_text(str(status.path))}"
