"""A LoRA of the Library handed to the Preview, Analysis, Compatibility or Convert page, and
the epochs of a training handed to the Compatibility page (`send_epochs`).

The window calls `send_lora` with its pages; the page receives the file and is shown, nothing
starts. A page that is working is not changed (a change of its fields would stop the work):
the answer says to wait. `confirm` asks before a file chosen in Convert is replaced. Returns ""
when done, else why nothing was changed.
"""

from collections.abc import Callable, Mapping
from pathlib import Path

from PySide6.QtWidgets import QWidget

from anima_merger.i18n import t
from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.viewmodel.analysis_form import AnalysisMode
from anima_merger.viewmodel.compat_form import MAX_LORAS as MAX_COMPAT_LORAS
from anima_merger.viewmodel.library_epochs_handoff import replace_epochs_question
from anima_merger.viewmodel.library_handoff import (
    SendTarget,
    full_text,
    page_name,
    replace_question,
    rows_with,
)
from anima_merger.viewmodel.preview_form import MAX_PAGE_LORAS
from anima_merger.viewmodel.preview_grid_memory import IMAGE_MODE

type Confirm = Callable[[str], bool]  # a question: True to go on


def _busy(target: SendTarget) -> str:
    return t(
        "The {page} page is working. Wait until it ends, or cancel it there, then send the LoRA "
        "again.",
        page=page_name(target),
    )


def _to_preview(page: QWidget, path: Path, _confirm: Confirm) -> str:
    if not isinstance(page, PreviewPage):
        return t("This window has no Preview page.")
    # A preview that runs goes on: it uses the form as it was when it started.
    if not page.fields.add_lora(path):
        return full_text(SendTarget.PREVIEW, MAX_PAGE_LORAS)
    page.set_mode(IMAGE_MODE)
    return ""


def _to_analysis(page: QWidget, path: Path, _confirm: Confirm) -> str:
    if not isinstance(page, AnalysisPage):
        return t("This window has no Analysis page.")
    if page.is_running():
        return _busy(SendTarget.ANALYSIS)
    page.fields.set_mode(AnalysisMode.FILE)
    page.fields.file.set_path(str(path))
    return ""


def _to_compat(page: QWidget, path: Path, _confirm: Confirm) -> str:
    if not isinstance(page, CompatPage):
        return t("This window has no Compatibility page.")
    if page.is_running():
        return _busy(SendTarget.COMPAT)
    rows = rows_with(page.fields.current_form().loras, path, MAX_COMPAT_LORAS)
    if rows is None:
        return full_text(SendTarget.COMPAT, MAX_COMPAT_LORAS)
    page.measure_rows(rows)
    return ""


def _to_remap(page: QWidget, path: Path, confirm: Confirm) -> str:
    if not isinstance(page, ConvertPage):
        return t("This window has no Convert and remap page.")
    # A job that runs goes on: it has the values it was started with.
    form = page.fields.current_form()
    question = replace_question(form.file, form.out, path)
    if question and not confirm(question):
        return t("Nothing was changed: the Convert and remap page keeps its file.")
    page.fields.set_remap(path)
    return ""


_SENDERS: dict[SendTarget, Callable[[QWidget, Path, Confirm], str]] = {
    SendTarget.PREVIEW: _to_preview,
    SendTarget.ANALYSIS: _to_analysis,
    SendTarget.COMPAT: _to_compat,
    SendTarget.REMAP: _to_remap,
}


def send_lora(
    pages: Mapping[str, QWidget],
    show_page: Callable[[str], None],
    target: SendTarget,
    path: Path,
    confirm: Confirm,
) -> str:
    page = pages.get(target.value)
    if page is None:
        return t("This window has no {page} page.", page=page_name(target))
    problem = _SENDERS[target](page, path, confirm)
    if not problem:
        show_page(target.value)
    return problem


def send_epochs(
    pages: Mapping[str, QWidget],
    show_page: Callable[[str], None],
    paths: tuple[Path, ...],
    confirm: Confirm,
) -> str:
    """Put the epochs `paths` of a training in the epochs mode of the Compatibility page (Some
    files) and show it; nothing starts. Returns "" when done, else why nothing was changed."""
    page = pages.get(SendTarget.COMPAT.value)
    if not isinstance(page, CompatPage):
        return t("This window has no Compatibility page.")
    if page.is_running():
        return t(
            "The Compatibility page is working. Wait until it ends, or cancel it there, then "
            "press Analyze all epochs again."
        )
    question = replace_epochs_question(page.epochs_fields.current_form().files, paths)
    if question and not confirm(question):
        return t("Nothing was changed: the Compatibility page keeps its epochs.")
    page.compare_epoch_files(tuple(str(path) for path in paths))
    show_page(SendTarget.COMPAT.value)
    return ""
