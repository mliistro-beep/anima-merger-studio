"""Whether the Preview page can make an image now: the runtime and the two models (no Qt).

The same facts `generate` checks first (`cli_generate_plan`): the install steps of the runtime
and the state of the text encoder and the VAE. The page reads them off its thread and, when
something is missing, says what and offers the Runtime and models window (M4.7a). The GPU check
does not count here: without a usable GPU it never passes, and `generate --check` says so.
"""

import os
from dataclasses import dataclass

import anima_merger
from anima_merger.bootstrap.plan import install_pending, running_app_source
from anima_merger.cli_generate_context import load_context
from anima_merger.cli_generate_models import model_statuses
from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.runtime.model_check import ModelState


@dataclass(frozen=True)
class Readiness:
    runtime_missing: bool
    models_missing: tuple[str, ...]  # the labels of the models that are not ready
    problem: str = ""  # the settings or the data folder cannot be read: why

    @property
    def complete(self) -> bool:
        return not (self.runtime_missing or self.models_missing or self.problem)


def read_readiness() -> Readiness:
    """The facts, read now; nothing is created or written. A file that cannot be read becomes
    the `problem` of the result, never an exception."""
    try:
        return _read()
    except AnimaMergerError as problem:
        return Readiness(runtime_missing=False, models_missing=(), problem=str(problem))
    except OSError as problem:
        return Readiness(runtime_missing=False, models_missing=(), problem=_os_problem(problem))


def _read() -> Readiness:
    context = load_context()
    pending = install_pending(
        context.paths, running_app_source(os.environ), anima_merger.__version__
    )
    missing = tuple(
        status.model.label
        for status in model_statuses(context.settings)
        if status.state is not ModelState.READY
    )
    return Readiness(runtime_missing=pending, models_missing=missing)


def _os_problem(problem: OSError) -> str:
    reason = problem.strerror or type(problem).__name__
    return reason if problem.filename is None else f"{problem.filename}: {reason}"


def readiness_text(ready: Readiness) -> str:
    """What is missing and what to do, or "" when nothing is."""
    if ready.problem:
        return t(
            "The settings could not be read, so the page cannot tell whether an image can be "
            "made: {problem}",
            problem=ready.problem,
        )
    models = ", ".join(ready.models_missing)
    if ready.runtime_missing and models:
        return t(
            "Before the first image the runtime must be installed and these models made ready: "
            "{models}. Open Runtime and models to see what to do.",
            models=models,
        )
    if ready.runtime_missing:
        return t(
            "Before the first image the runtime must be installed. Open Runtime and models to "
            "see what to do."
        )
    if models:
        return t(
            "Before the first image these models must be made ready: {models}. Open Runtime "
            "and models to link your copy or download them.",
            models=models,
        )
    return ""
