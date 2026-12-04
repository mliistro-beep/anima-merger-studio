"""The folders of the Library (in the Settings page) and the scan job (in the Queue).

A folder is saved at once when it is added or removed, like the images folder: it is a choice
the user makes on purpose. The scan runs as `anima-merger library scan` in the Queue, like every
long job of the app (decision of M4.0): its progress is there, and Cancel stops it after saving
what was read.
"""

import os
from pathlib import Path

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.spec import JobSpec
from anima_merger.runtime.settings import (
    Settings,
    load_settings,
    save_settings,
    with_library_dir,
    without_library_dir,
)
from anima_merger.viewmodel.job_reason import job_reason


class FolderRefused(AnimaMergerError):
    """The folder given cannot be a folder of the Library; the message says what to do."""


def add_folder(settings_path: Path, text: str) -> Settings:
    """Add the folder written in `text` to the Library and save the settings."""
    written = text.strip()
    if not written or not os.path.isabs(written):
        raise FolderRefused(t("Write the full path of a folder, or choose it with Add folder."))
    folder = Path(os.path.normpath(written))
    if not folder.is_dir():
        raise FolderRefused(
            t(
                "{folder}: this folder does not exist. Check the spelling, or that the drive is "
                "connected.",
                folder=str(folder),
            )
        )
    settings = with_library_dir(load_settings(settings_path), folder)
    save_settings(settings_path, settings)
    return settings


def remove_folder(settings_path: Path, folder: Path) -> Settings:
    """Take `folder` out of the Library (no file is touched) and save the settings."""
    settings = without_library_dir(load_settings(settings_path), folder)
    save_settings(settings_path, settings)
    return settings


def scan_job() -> JobSpec:
    return JobSpec(t("Scan the LoRA Library"), ("library", "scan"))


def scan_end_text(job: JobSnapshot) -> tuple[str, bool]:
    """What to say when a scan ended, and whether it is an error."""
    if job.status is JobStatus.FINISHED:
        return t("The scan is done."), False
    if job.status is JobStatus.CANCELLED and job.exit_code is None and job.progress is None:
        return t("The scan was cancelled before it started; nothing changed."), False
    if job.status is JobStatus.CANCELLED:
        return t("The scan was stopped; what it had read is saved."), False
    reason = job_reason(job) or t("see its log in the Queue page")
    return t("The scan failed: {reason}", reason=reason), True
