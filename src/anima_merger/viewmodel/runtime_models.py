"""The models part of the Runtime and models window (no Qt).

The previews need two files of the catalog, the text encoder and the VAE. As in Anima LoRA
Studio, the user can point to a copy already on the disk, so nothing is downloaded twice: the
window first refuses at once a file that cannot be the model (`choice_problem`: suffix, regular
file, size), then runs `anima-merger models link` as a job of the queue, which computes the
SHA-256 with progress and cancel and saves the link; the file is used where it is, never copied.
`model_entries` also lists the files of the right name and size found in the usual folders
(Krita, ComfyUI, Lora Studio, the app's own `models/`); they pass the same check when chosen.
Download is the last resort, asked for with `download_question`; Unlink only edits the settings
(`unlink_model`), the file stays.

The texts of the command (its errors are in English) are shown after a sentence of our own.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.i18n import N_, t
from anima_merger.jobs.display import human_size
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.spec import JobSpec
from anima_merger.runtime.model_catalog import CATALOG, CatalogModel
from anima_merger.runtime.model_check import (
    ModelFileError,
    ModelState,
    check_model_candidate,
    file_facts,
    model_state,
)
from anima_merger.runtime.model_download import source_url
from anima_merger.runtime.model_search import find_candidates, real_path
from anima_merger.runtime.settings import (
    Settings,
    load_settings,
    save_settings,
    without_linked_model,
)

LINK, VERIFY, DOWNLOAD = "link", "verify", "download"
_COMMAND = "models"
_ERROR_PREFIX = "anima-merger: error: "

_STATE_WORDS = {
    ModelState.READY: N_("Ready"),
    ModelState.RECHECK: N_("Check again"),
    ModelState.FILE_GONE: N_("File not found"),
    ModelState.MISSING: N_("Not linked"),
}
_RECHECK = N_(
    "The file changed since its content was checked, or the app expects another file now. "
    "Press Verify to check it again (it reads the whole file), or choose another copy."
)
_GONE = N_(
    "The linked file is no longer where it was. Press Choose file to point to where it is now, "
    "or to another copy."
)
_MISSING_FOUND = N_(
    "The previews need it. Files with the right name and size were found below: press Use this "
    "on one to check its content and link it. Or press Choose file for a copy elsewhere, or "
    "Download."
)
_MISSING = N_(
    "The previews need it. If you have it already (Krita AI Diffusion, ComfyUI and Anima LoRA "
    "Studio use the same file), press Choose file; else press Download."
)


@dataclass(frozen=True)
class ModelEntry:
    """One model of the catalog as the window shows it."""

    model: CatalogModel
    state: ModelState
    path: Path | None  # the linked file, None when there is no link
    found: tuple[Path, ...]  # files on the disk that may be it, not the linked one

    @property
    def advice(self) -> str:
        """What to do, in the words of the buttons of the window; empty when ready."""
        if self.state is ModelState.READY:
            return ""
        if self.state is ModelState.RECHECK:
            return t(_RECHECK)
        if self.state is ModelState.FILE_GONE:
            return t(_GONE)
        return t(_MISSING_FOUND) if self.found else t(_MISSING)


def model_entries(
    settings: Settings, roots: Sequence[Path], catalog: Sequence[CatalogModel] = CATALOG
) -> tuple[ModelEntry, ...]:
    """The models of `catalog`, with the files found in `roots` for those that are not ready.
    Only sizes and times are read, not the content."""
    entries = []
    for model in catalog:
        link = settings.linked_model(model.key)
        facts = None if link is None else file_facts(link.path)
        state = model_state(model, link, facts)
        found: tuple[Path, ...] = ()
        if state is not ModelState.READY:
            linked = None if link is None else real_path(link.path)
            found = tuple(
                path for path in find_candidates(model, roots) if real_path(path) != linked
            )
        entries.append(ModelEntry(model, state, None if link is None else link.path, found))
    return tuple(entries)


def state_text(state: ModelState) -> str:
    return t(_STATE_WORDS[state])


def choice_problem(model: CatalogModel, path: Path) -> str | None:
    """Why the file at `path` cannot be `model`, found without reading it; None when only the
    SHA-256 can tell."""
    try:
        check_model_candidate(model, path)
    except ModelFileError as exc:
        return str(exc)
    return None


def link_job(model: CatalogModel, path: Path) -> JobSpec:
    """`anima-merger models link KEY FILE`; the file goes after `--`, as a full path."""
    full = os.path.abspath(path)
    label = t(
        "Check and link the {model}: {name}",
        model=model.label,
        name=short_text(Path(full).name),
    )
    return JobSpec(label, (_COMMAND, LINK, "--", model.key, full))


def verify_job() -> JobSpec:
    return JobSpec(t("Check the linked models again"), (_COMMAND, VERIFY))


def download_job(model: CatalogModel) -> JobSpec:
    label = t("Download the {model}", model=model.label)
    return JobSpec(label, (_COMMAND, DOWNLOAD, "--", model.key))


def download_question(model: CatalogModel, models_dir: Path) -> str:
    """What the window asks before a download: what, how big, from where, to where."""
    return t(
        "Download the {model} ({size}) from {url} into {folder}? Do it only if you do not "
        "have the file already: a copy on your disk can be chosen with Choose file. The "
        "download can be stopped and goes on later from where it stopped; the file is linked "
        "only if its SHA-256 is the expected one.",
        model=model.label,
        size=human_size(model.size),
        url=source_url(model),
        folder=str(models_dir),
    )


def unlink_model(settings_path: Path, model: CatalogModel) -> str:
    """Forget the link of `model` in the settings file and say so; the file is not touched."""
    try:
        settings = load_settings(settings_path)
        link = settings.linked_model(model.key)
        if link is None:
            return t("The {model} was not linked: nothing changed.", model=model.label)
        save_settings(settings_path, without_linked_model(settings, model.key))
    except (AnimaMergerError, OSError) as exc:
        return t("The {model} was not unlinked: {reason}", model=model.label, reason=str(exc))
    return t(
        "The {model} is no longer linked. The file stays where it is: {path}",
        model=model.label,
        path=str(link.path),
    )


def _reason(job: JobSnapshot) -> str:
    """The last error line of the command, without its program prefix."""
    for line in reversed(job.error_lines):
        if line.strip():
            return line.removeprefix(_ERROR_PREFIX).strip()
    return ""


def _name(model: CatalogModel | None) -> str:
    return "" if model is None else model.label


def _failed(kind: str, model: CatalogModel | None, reason: str) -> str:
    if kind == VERIFY:
        headline = t(
            "At least one linked file is not the expected one; the links are kept, and the "
            "previews will not use that file until it passes."
        )
    elif kind == DOWNLOAD:
        headline = t("The {model} could not be downloaded.", model=_name(model))
    else:
        headline = t("The file was not linked as the {model}.", model=_name(model))
    if not reason:
        return headline + " " + t("Open the Queue page and read the log of the job to see why.")
    return headline + " " + reason


def job_end_text(kind: str, model: CatalogModel | None, job: JobSnapshot) -> str:
    """One answer for a link, a verify or a download that ended."""
    if job.status is JobStatus.FINISHED:
        if kind == VERIFY:
            return t("The linked files are as they were checked: their content is right.")
        if kind == DOWNLOAD:
            return t(
                "The {model} was downloaded and linked: its SHA-256 is right.", model=_name(model)
            )
        return t(
            "The {model} is linked: its SHA-256 is right, and the file is used where it is.",
            model=_name(model),
        )
    if job.status is JobStatus.CANCELLED:
        if kind == VERIFY:
            return t("The check was stopped; the links stay as they were.")
        if kind == DOWNLOAD:
            return t(
                "The download was stopped. Press Download again: it goes on from where it stopped."
            )
        return t("The check was stopped; nothing was linked.")
    return _failed(kind, model, _reason(job))
