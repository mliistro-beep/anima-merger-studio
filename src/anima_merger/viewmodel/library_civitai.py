"""The Civitai tab of the Library page and the choice of the sites in Settings (no Qt).

The search runs as `anima-merger library civitai` in the Queue, like the scan: the command asks
the sites of the settings, keeps the answers in the index, and the page reads it again when the
job ends. `civitai_view` says what the tab shows for the selected file; texts that come from
Civitai are shown as plain text by the widgets, never as HTML.
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.spec import JobSpec
from anima_merger.library.civitai_parse import ANIMA_BASE
from anima_merger.library.edit import DataChange, set_run_data
from anima_merger.library.index_file import index_lock, load_index, save_index
from anima_merger.library.model import CivitaiFacts, FileFacts, LibraryIndex
from anima_merger.library.moves import HashFn
from anima_merger.runtime.settings import (
    CivitaiChoice,
    Settings,
    load_settings,
    save_settings,
    with_civitai_sites,
)
from anima_merger.viewmodel.job_reason import job_reason
from anima_merger.viewmodel.library_detail import CERTAIN, PROBABLE, DetailRow

_NS = 1_000_000_000


@dataclass(frozen=True)
class CivitaiView:
    note: str  # what to know first (or what to do), "" when nothing
    rows: tuple[DetailRow, ...] = ()
    url: str | None = None
    words: tuple[str, ...] = ()  # the trigger words of Civitai, for "Use these trigger words"
    can_search: bool = False
    answered: bool = False  # an answer is kept (found or not found): "Ask again" asks anew
    has_file: bool = True  # an epoch is selected: its own search can start


def set_civitai_sites(settings_path: Path, choice: CivitaiChoice) -> Settings:
    """Save the sites the Library may ask (`off`: none) at once, like the folders."""
    settings = with_civitai_sites(load_settings(settings_path), choice)
    save_settings(settings_path, settings)
    return settings


def civitai_job(path: Path | None, *, refresh: bool = False) -> JobSpec:
    """The job that looks up the file at `path`, or every file of the Library (None)."""
    args = ("library", "civitai", "--all" if path is None else str(path))
    label = t("Look up on Civitai") if path is not None else t("Look up the Library on Civitai")
    return JobSpec(label, (*args, "--refresh") if refresh else args)


def civitai_end_text(job: JobSnapshot) -> tuple[str, bool]:
    """What to say when a search ended, and whether it is an error."""
    if job.status is JobStatus.FINISHED:
        return t("The Civitai search is done."), False
    if job.status is JobStatus.CANCELLED:
        return t("The Civitai search was stopped; the answers received are kept."), False
    reason = job_reason(job) or t("see its log in the Queue page")
    return t("The Civitai search failed: {reason}", reason=reason), True


def _date(ns: int) -> str:
    return datetime.fromtimestamp(ns / _NS).strftime("%Y-%m-%d")


def _found_rows(item: CivitaiFacts) -> tuple[DetailRow, ...]:
    how = CERTAIN if item.verified else PROBABLE
    rows = [
        DetailRow(t("Site"), f"civitai.{item.site}", CERTAIN),
        DetailRow(t("Model"), item.model_name or "-", how),
        DetailRow(t("Version"), item.version_name or "-", how),
    ]
    optional = (
        (t("Type"), item.model_type),
        (t("Creator"), item.creator),
        (t("Base model"), item.base_model),
        (t("Trigger words"), ", ".join(item.trained_words) or None),
        (t("Tags"), ", ".join(item.tags) or None),
    )
    rows += [DetailRow(label, value, how) for label, value in optional if value]
    if item.source == "file":
        source = t("the .civitai.info file beside the LoRA (no network)")
        rows.append(DetailRow(t("Source"), source, CERTAIN))
        rows.append(DetailRow(t("File date"), _date(item.checked_at_ns)))
    else:
        rows.append(DetailRow(t("Source"), t("a search of this app"), CERTAIN))
        rows.append(DetailRow(t("Checked"), _date(item.checked_at_ns)))
    return tuple(rows)


def _found_note(item: CivitaiFacts) -> str:
    notes = []
    if not item.verified:
        notes.append(
            t("Civitai gave no SHA-256 to compare: it is probably the same file, not certainly.")
        )
    if item.base_model is not None and item.base_model != ANIMA_BASE:
        notes.append(
            t(
                "Base model {base}, not Anima: made for another model, it may not work on Anima "
                "(probable).",
                base=item.base_model,
            )
        )
    if not item.model_checked:
        notes.append(t("Creator and tags could not be asked: they are asked again next time."))
    return " ".join(notes)


def civitai_view(
    answers: tuple[CivitaiFacts, ...], choice: CivitaiChoice, facts: FileFacts | None
) -> CivitaiView:
    """What the Civitai tab shows for the selected file (`civitai_of` gives `answers`)."""
    can_search = choice != "off"
    if facts is None:  # the whole Library can still be looked up
        return CivitaiView(
            t("Select an epoch to see what Civitai says about it."),
            can_search=can_search,
            has_file=False,
        )
    found = next((item for item in answers if item.found), None)
    if found is not None:
        return CivitaiView(
            _found_note(found),
            _found_rows(found),
            found.url,
            found.trained_words,
            can_search,
            answered=True,
        )
    if not can_search:
        return CivitaiView(
            t(
                "Civitai is off: nothing is sent. To look this file up, turn it on in Settings "
                "(only the SHA-256 of the file is sent, to the sites you choose)."
            )
        )
    if answers:
        sites = ", ".join(f"civitai.{item.site}" for item in answers)
        when = _date(max(item.checked_at_ns for item in answers))
        return CivitaiView(
            t(
                "Not found on {sites} (checked {when}). The file may not be published, or be a "
                "private copy. With Ask again it is asked once more.",
                sites=sites,
                when=when,
            ),
            can_search=True,
            answered=True,
        )
    if facts.made_by_app:
        return CivitaiView(
            t(
                "Made by this app: it is not on Civitai, but its sources may be. With Look up "
                "it is asked anyway."
            ),
            can_search=True,
        )
    return CivitaiView(
        t("Not looked up yet: with Look up, Civitai is asked about this file."), can_search=True
    )


def use_civitai_words(
    index_path: Path, path: Path, words: tuple[str, ...], hash_file: HashFn
) -> LibraryIndex:
    """Make the trigger words of Civitai the trigger words of the training of the file."""
    with index_lock(index_path):
        index = load_index(index_path)
        changed = set_run_data(index, path, DataChange(triggers=words), hash_file)
        save_index(index_path, changed)
    return changed
