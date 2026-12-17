"""The main window: a sidebar with the pages, and what the app remembers between runs.

The window builds the pages of the registry (`pages.PAGES`) and carries the hand-overs between
them (Compatibility to Merge LoRA and to Fix conflict, and back). The size, position
and last page are kept in the `QSettings` the window is given (the real one in `main.py`, a
temporary file in the tests). Closing the window stops the jobs: it asks first when some are
running or waiting, cancels them, and waits until their processes are gone.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import cast

from PySide6.QtCore import QByteArray, QLocale, QSettings, Qt
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QHBoxLayout,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from anima_merger.i18n import N_, current_language, t
from anima_merger.ui.about_dialog import AboutDialog
from anima_merger.ui.background_call import wait_for_calls
from anima_merger.ui.compat_fix_page import CompatFixPage
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.history_send import load_into_page
from anima_merger.ui.job_worker import JobWorker
from anima_merger.ui.library_page import LibraryPage
from anima_merger.ui.library_send import send_epochs, send_lora
from anima_merger.ui.lora_merge_page import LoraMergePage
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.pages import PAGES, PageContext, PageSpec
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.ui.queue_page import QueuePage
from anima_merger.ui.runtime_dialog import RuntimeDialog
from anima_merger.ui.settings_page import SettingsPage
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.message_box import ask_yes_no, tell
from anima_merger.ui.widgets.mode_switch import ModeController
from anima_merger.ui.widgets.page_buttons import PageButtons
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_handoff import FixPair, replaced_files
from anima_merger.viewmodel.compat_run import dropped_loras
from anima_merger.viewmodel.history_resume import page_of
from anima_merger.viewmodel.library_handoff import SendTarget
from anima_merger.viewmodel.merge_form import InvalidMergeForm, MergeForm
from anima_merger.viewmodel.merge_validation import validate_form as validate_merge
from anima_merger.viewmodel.modes import UiMode, mode_from_setting
from anima_merger.viewmodel.preview_explore_form import (
    ExploreForm,
    merge_form_for,
    replaces_merge_choices,
)
from anima_merger.viewmodel.preview_form import InvalidPreviewForm
from anima_merger.viewmodel.preview_handoff import LoraHandoff, lost_loras
from anima_merger.viewmodel.preview_merge import temporary_merge

APP_NAME = "Anima Merger Studio"
_GEOMETRY_KEY = "window/geometry"
_LAST_PAGE_KEY = "window/last_page"
_MODE_KEY = "window/mode"
_DEFAULT_SIZE = (1100, 700)
_SIDEBAR_WIDTH = 190
_CALLS_WAIT_MS = 2000  # how long closing waits for the background calls (never for ever)
_NOT_PREVIEWED = ("out", "precision")  # fields of the Merge page a preview does not use


STOPPING_TEXT = N_("Stopping jobs...")
STILL_STOPPING_TEXT = N_(
    "A job is still stopping, so the window stays open: closing it now could leave a program "
    "running or a half-written file behind. Wait a minute, then close the window again. If the "
    "job never stops, end the 'anima-merger' process from your task manager; a file that ends "
    "in .partial is unfinished and can be deleted."
)


def close_question_text(running: int) -> str:
    """The question asked when the window closes with jobs running or waiting."""
    return t(
        "Closing the window cancels the jobs that are still running or waiting ({running} now). "
        "A file being written is removed, so nothing half-written is kept.\n\n"
        "Close the window and cancel them?",
        running=running,
    )


def ask_to_replace(parent: QWidget, text: str) -> bool:
    """The default question before a hand-over takes LoRAs out of a page: True to go on."""
    return ask_yes_no(parent, APP_NAME, text)


def ask_to_stop_jobs(parent: QWidget, running: int) -> bool:
    """The default question when the window closes with work running: True to go on."""
    return ask_yes_no(parent, APP_NAME, close_question_text(running))


def tell_still_stopping(parent: QWidget, text: str) -> None:
    """The default notice when a job did not stop in time and the window stays open."""
    tell(parent, APP_NAME, text)


class MainWindow(QWidget):
    def __init__(
        self,
        store: QSettings,
        settings_path: Path,
        worker: JobWorker,
        *,
        confirm_close: Callable[[int], bool] | None = None,
        notify: Callable[[str], None] | None = None,
        confirm_replace: Callable[[str], bool] | None = None,
        specs: tuple[PageSpec, ...] = PAGES,
        locale_name: Callable[[], str] = lambda: QLocale().name(),
    ) -> None:
        super().__init__()
        self._store = store
        self.settings_path = settings_path
        self.worker = worker
        self._specs = specs
        self._keys = tuple(spec.key for spec in specs)
        self._confirm_close = confirm_close or (lambda running: ask_to_stop_jobs(self, running))
        self._notify = notify or (lambda text: tell_still_stopping(self, text))
        self._confirm_replace = confirm_replace or (lambda text: ask_to_replace(self, text))
        self.setWindowTitle(APP_NAME)
        self.sidebar = PageButtons()
        self.sidebar.setFixedWidth(_SIDEBAR_WIDTH)
        self.sidebar.setAccessibleName(t("Pages"))
        self.stack = QStackedWidget()
        self.status_label = plain_label("", wrap=True)
        self.modes = ModeController(mode_from_setting(store.value(_MODE_KEY)), self)
        context = PageContext(
            worker,
            settings_path,
            locale_name,
            self.modes,
            current_language,  # the language of the labels: the cards never get ahead of them
            self.use_in_lora_merge,
            self.use_in_compat_fix,
            self.check_in_compat,
            self.open_runtime_dialog,
            store,
            self.use_in_merge,
            self.try_in_preview,
            self.loras_in_preview,
            self.change_images_folder,
            self.change_library_folders,
            self.send_from_library,
            self.load_from_history,
            self.picture_in_preview,
            self.show_page,
            compare_epochs=self.compare_epochs_from_library,
        )
        self.runtime_dialog: RuntimeDialog | None = None
        self.about_dialog: AboutDialog | None = None
        self._pages: dict[str, QWidget] = {}
        for spec in specs:
            self._pages[spec.key] = spec.build(context)
            self.sidebar.add_page(
                t(spec.title), t(spec.summary), t(spec.group) if spec.group else ""
            )
            self.stack.addWidget(self._pages[spec.key])
        settings, preview = self._pages.get("settings"), self._pages.get("preview")
        if isinstance(settings, SettingsPage) and isinstance(preview, PreviewPage):
            settings.images_box.unsaved.connect(preview.images_bar.set_unsaved)
        library = self._pages.get("library")
        if isinstance(settings, SettingsPage) and isinstance(library, LibraryPage):
            settings.settings_saved.connect(library.settings_changed)
        self.sidebar.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.about_button = QPushButton(t("Information"))
        self.about_button.setToolTip(t("Version, license and credits of the app"))
        self.about_button.setFixedWidth(_SIDEBAR_WIDTH)
        self.about_button.clicked.connect(self.open_about_dialog)
        side = QVBoxLayout()
        side.addWidget(self.sidebar, 1)
        side.addWidget(self.about_button)
        body = QHBoxLayout()
        body.addLayout(side)
        body.addWidget(self.stack, 1)
        layout = QVBoxLayout(self)
        self.advanced_check = QCheckBox(t("Advanced mode"))
        self.advanced_check.setToolTip(
            t(
                "Off (Simple): only the options most people need. On (Advanced): every option. "
                "Switching never loses what you typed."
            )
        )
        self.advanced_check.setChecked(self.modes.mode() is UiMode.ADVANCED)
        self.advanced_check.toggled.connect(self._on_advanced_toggled)
        bottom = QHBoxLayout()
        bottom.addWidget(self.status_label, 1)
        bottom.addWidget(self.advanced_check)
        self.modes_help = HelpButton("app.limit.modes", current_language)
        bottom.addWidget(self.modes_help)
        layout.addLayout(body, 1)
        layout.addLayout(bottom)
        self._restore()

    def open_about_dialog(self) -> AboutDialog:
        """Show Information (version, license, credits), made once and kept."""
        if self.about_dialog is None:
            self.about_dialog = AboutDialog(parent=self)
        self.about_dialog.show()
        self.about_dialog.raise_()
        self.about_dialog.activateWindow()
        return self.about_dialog

    def open_runtime_dialog(self) -> RuntimeDialog:
        """Show the Runtime and models window, made once and kept: a job it started keeps its
        place when it is closed and opened again."""
        if self.runtime_dialog is None:
            self.runtime_dialog = RuntimeDialog(
                self.worker, self.settings_path, current_language, parent=self
            )
            settings = self._pages.get("settings")
            if isinstance(settings, SettingsPage):
                self.runtime_dialog.models_changed.connect(settings.refresh_models)
                # The data folder of the download question follows the settings just saved.
                settings.settings_saved.connect(self.runtime_dialog.refresh_after_save)
            preview = self._pages.get("preview")
            if isinstance(preview, PreviewPage):
                self.runtime_dialog.models_changed.connect(preview.refresh_readiness)
        else:
            self.runtime_dialog.refresh()
        self.runtime_dialog.show()
        self.runtime_dialog.raise_()
        self.runtime_dialog.activateWindow()
        return self.runtime_dialog

    @property
    def queue_page(self) -> QueuePage:
        return cast(QueuePage, self._pages["queue"])

    @property
    def settings_page(self) -> SettingsPage:
        return cast(SettingsPage, self._pages["settings"])

    def _on_advanced_toggled(self, checked: bool) -> None:
        self.modes.set_mode(UiMode.ADVANCED if checked else UiMode.SIMPLE)

    def use_in_lora_merge(self, rows: tuple[BakeLoraRow, ...]) -> str:
        """Show the Merge LoRA page with these LoRA rows instead of its list; its other choices
        (mode, rank, output) stay as the user left them. Returns "" when done, else why nothing
        was changed: a recipe is being read into that page (it would put its own LoRAs back), or
        the user did not want to lose the other LoRAs of its list."""
        page = self._pages.get("lora-merge")
        if not isinstance(page, LoraMergePage):
            return t("This window has no Merge LoRA page.")
        if page.recipe.is_loading():
            return t(
                "The Merge LoRA page is reading a recipe, which would put its own LoRAs back. "
                "Wait until the recipe is in the form, then press the button again."
            )
        fields = page.fields
        current = fields.current_form()
        dropped = dropped_loras(current.loras, rows)
        if dropped and not self._confirm_replace(
            t(
                "The list of the Merge LoRA page has other LoRAs: {names}. Replace the list with "
                "the LoRAs of this check? The other choices of that page stay.",
                names=", ".join(dropped),
            )
        ):
            return t("Nothing was changed: the Merge LoRA page keeps its LoRAs.")
        fields.set_form(replace(current, loras=rows))
        self.show_page("lora-merge")
        return ""

    def use_in_compat_fix(self, pair: FixPair) -> str:
        """Show the Fix conflict page with the two LoRAs of `pair`; its other choices stay.
        Returns "" when done, else why nothing was changed: a recipe is being read into that
        page, or the user did not want to lose the other LoRAs it had."""
        page = self._pages.get("compat-fix")
        if not isinstance(page, CompatFixPage):
            return t("This window has no Fix conflict page.")
        refusal = page.refusal()
        if refusal:
            return refusal
        replaced = replaced_files(page.fields.current_form(), pair)
        if replaced and not self._confirm_replace(
            t(
                "The Fix conflict page has other LoRAs: {names}. Replace them with the two LoRAs "
                "of this check? The other choices of that page stay.",
                names=", ".join(replaced),
            )
        ):
            return t("Nothing was changed: the Fix conflict page keeps its LoRAs.")
        page.receive(pair)
        self.show_page("compat-fix")
        return ""

    def check_in_compat(self, rows: tuple[BakeLoraRow, ...]) -> str:
        """Show the Compatibility page, in the mode of the LoRAs used together, with these rows
        instead of its list. Returns "" when done, else why nothing was changed."""
        page = self._pages.get("compatibility")
        if not isinstance(page, CompatPage):
            return t("This window has no Compatibility page.")
        dropped = dropped_loras(page.fields.current_form().loras, rows)
        if dropped and not self._confirm_replace(
            t(
                "The list of the Compatibility page has other LoRAs: {names}. Replace the list "
                "with the reference and the new LoRA?",
                names=", ".join(dropped),
            )
        ):
            return t("Nothing was changed: the Compatibility page keeps its LoRAs.")
        page.measure_rows(rows)
        self.show_page("compatibility")
        return ""

    def use_in_merge(self, options: ExploreForm, weight_seed: int) -> str:
        """Show the Merge page with the merge of one image of an exploration: its models,
        method, random weights of `weight_seed` and bounds; its other choices stay. Returns ""
        when done, else why nothing was changed."""
        page = self._pages.get("merge")
        if not isinstance(page, MergePage):
            return t("This window has no Merge page.")
        if page.recipe.is_loading():
            return t(
                "The Merge page is reading a recipe, which would put its own choices back. Wait "
                "until the recipe is in the form, then press the button again."
            )
        current = page.fields.current_form()
        try:
            wanted = merge_form_for(current, options, weight_seed)
        except InvalidPreviewForm as problem:
            return str(problem)
        names = ", ".join(Path(text).name for text in current.models())
        if replaces_merge_choices(current, wanted) and not self._confirm_replace(
            t(
                "The Merge page has other models or weights ({names}). Replace its models, "
                "method and weights with the merge of this image? Its precision, its file and "
                "its other choices stay.",
                names=names,
            )
        ):
            return t("Nothing was changed: the Merge page keeps its models and weights.")
        page.fields.set_form(wanted)
        self.show_page("merge")
        return ""

    def try_in_preview(self, form: MergeForm, counts: tuple[int | None, ...]) -> str:
        """Show the Preview page with the merge of the Merge page as a temporary merge. Returns
        "" when done, else why nothing was sent: a problem of that form (the output file and
        the precision do not matter: the preview merges in memory and saves nothing), or a merge
        that cannot be made."""
        page = self._pages.get("preview")
        if not isinstance(page, PreviewPage):
            return t("This window has no Preview page.")
        problems = [p for p in validate_merge(form, counts) if p.field not in _NOT_PREVIEWED]
        if problems:
            return t(
                "Fix the Merge page first, then press the button again: {problem}",
                problem=problems[0].text,
            )
        try:
            merge = temporary_merge(form, counts[0] if counts else None)
        except InvalidMergeForm as problem:
            return str(problem)
        page.receive_merge(merge)
        self.show_page("preview")
        return ""

    def loras_in_preview(self, sent: LoraHandoff) -> str:
        """Show the Preview page, in the Image mode, with the LoRAs `sent` instead of its
        list; its other choices stay and nothing starts. Returns "" when done, else why nothing
        was changed."""
        page = self._pages.get("preview")
        if not isinstance(page, PreviewPage):
            return t("This window has no Preview page.")
        lost = lost_loras(page.fields.current_form().loras, sent.rows)
        if lost and not self._confirm_replace(
            t(
                "These LoRAs would be taken out of the list of the Preview page: {names}. Replace "
                "the list with the two LoRAs sent? The other choices of that page stay.",
                names=", ".join(lost),
            )
        ):
            return t("Nothing was changed: the Preview page keeps its LoRAs.")
        page.receive_loras(sent)
        self.show_page("preview")
        return ""

    def change_images_folder(self) -> None:
        """Show the Settings page with its Images folder field ready to be changed."""
        page = self._pages.get("settings")
        if isinstance(page, SettingsPage):
            self.show_page("settings")
            page.show_tab("general")
            page.images_dir_picker.edit.setFocus()

    def change_library_folders(self) -> None:
        """Show the Settings page at the folders of the LoRA Library."""
        page = self._pages.get("settings")
        if isinstance(page, SettingsPage):
            self.show_page("settings")
            page.show_tab("library")
            page.library_box.add_button.setFocus()

    def send_from_library(self, target: SendTarget, path: Path) -> str:
        """Hand the LoRA at `path` of the Library to another page and show it (`library_send`)."""
        return send_lora(self._pages, self.show_page, target, path, self._confirm_replace)

    def compare_epochs_from_library(self, paths: tuple[Path, ...]) -> str:
        """Show the Compatibility page comparing these epochs of a training (`library_send`)."""
        return send_epochs(self._pages, self.show_page, paths, self._confirm_replace)

    def load_from_history(self, command: str, path: Path) -> str:
        """Load the model at `path`, written by `command`, into the page of that operation and
        show it (`history_send`)."""
        key = page_of(command)
        if key is None or key not in self._keys:
            return t("This operation has no page that loads its files.")
        title = t(self._specs[self._keys.index(key)].title)
        return load_into_page(self._pages.get(key), title, lambda: self.show_page(key), path)

    def picture_in_preview(self, path: Path) -> str:
        """Show the Preview page and fill it with the settings of the picture at `path` (read off
        the window's thread; the page asks before a written prompt or LoRAs are lost)."""
        page = self._pages.get("preview")
        if not isinstance(page, PreviewPage):
            return t("This window has no Preview page.")
        problem = page.receive_picture(path, self._confirm_replace)
        if not problem:
            self.show_page("preview")
        return problem

    def show_page(self, key: str) -> None:
        self.sidebar.setCurrentRow(self._keys.index(key))

    def current_page_title(self) -> str:
        return t(self._specs[self.sidebar.currentRow()].title)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt's name
        running = self.worker.running_count()
        if running and not self._confirm_close(running):
            event.ignore()
            return
        if not self._stop_jobs():
            event.ignore()
            self._notify(t(STILL_STOPPING_TEXT))
            return
        wait_for_calls(_CALLS_WAIT_MS)  # a call stuck on a dead disk is left to the daemon thread
        self._remember()
        super().closeEvent(event)

    def _stop_jobs(self) -> bool:
        """Cancel the jobs and wait for them; True when they stopped. While it waits the window
        shows the wait cursor and says what it does."""
        if not self.worker.is_busy():
            return self.worker.shutdown()
        self.status_label.setText(t(STOPPING_TEXT))
        self.status_label.repaint()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            stopped = self.worker.shutdown()
        finally:
            QApplication.restoreOverrideCursor()
        self.status_label.setText("" if stopped else t(STILL_STOPPING_TEXT))
        return stopped

    def _restore(self) -> None:
        self.resize(*_DEFAULT_SIZE)
        geometry = self._store.value(_GEOMETRY_KEY)
        if isinstance(geometry, QByteArray | bytes):
            self.restoreGeometry(geometry)  # False for damaged data: the default size stays
        last = self._store.value(_LAST_PAGE_KEY)
        key = last if isinstance(last, str) and last in self._keys else self._keys[0]
        self.show_page(key)

    def _remember(self) -> None:
        self._store.setValue(_GEOMETRY_KEY, self.saveGeometry())
        self._store.setValue(_LAST_PAGE_KEY, self._keys[self.sidebar.currentRow()])
        self._store.setValue(_MODE_KEY, self.modes.mode().value)
        self._store.sync()
