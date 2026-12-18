"""The LoRA Library page: your LoRA files by training, with their facts and your data.

What the page shows is read off the window's thread (`viewmodel.library_state.read_library`) when
it is built, shown, after a scan and after a change of the folders in Settings. The scan is a job
of the Queue (`library scan`), with its progress and Cancel here; the page starts one by itself
only right after the first folder is added. Your data (type, trigger words, tags, note, chosen
epoch) and forgetting waiting data are written off the thread too: each reads `library.json`
again just before it writes, so a scan that runs meanwhile loses nothing. No LoRA file is ever
changed. Before a change of selection drops what you typed and did not save, the page asks.
"""

import dataclasses
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QFile, Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.hashing import sha256_of_file
from anima_merger.guide.error_groups import error_key
from anima_merger.i18n import t
from anima_merger.library.civitai_lookup import civitai_of
from anima_merger.library.civitai_pictures import run_pictures
from anima_merger.library.model import LibraryIndex
from anima_merger.library.named_files import KnownFile
from anima_merger.library.pictures_match import FoundPicture
from anima_merger.library.runs import Run, file_record_of
from anima_merger.runtime.settings import IMAGE_LEVELS, Settings
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.library_actions import LibraryActions
from anima_merger.ui.library_detail_view import LibraryDetailView
from anima_merger.ui.library_filters import LibraryFilterBar
from anima_merger.ui.library_scan import LibraryJob
from anima_merger.ui.library_user_box import LibraryUserBox
from anima_merger.ui.library_waiting import LibraryWaitingBox
from anima_merger.ui.widgets.fitting_scroll import fitting_scroll_area
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.library_civitai import (
    civitai_end_text,
    civitai_job,
    civitai_view,
    use_civitai_words,
)
from anima_merger.viewmodel.library_edit import (
    UserForm,
    forget_waiting,
    save_form,
    set_choice,
    set_cover,
    waiting_entries,
)
from anima_merger.viewmodel.library_folders import scan_end_text, scan_job
from anima_merger.viewmodel.library_handoff import SendTarget
from anima_merger.viewmodel.library_state import (
    LibraryState,
    first_scan_wanted,
    read_library,
    status_lines,
)
from anima_merger.viewmodel.library_table import (
    COLUMNS,
    column_titles,
    filtered,
    table_rows,
)
from anima_merger.viewmodel.library_trash import (
    TrashOutcome,
    TrashPlan,
    nothing_text,
    others_of,
    trash_end_text,
    trash_files,
    trash_plan,
    trash_question,
)
from anima_merger.viewmodel.library_trash_sources import SourcesRead, read_uses, uses_lines

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_KEY_ROLE = Qt.ItemDataRole.UserRole

type Confirm = Callable[[str], bool]

_ERRORS = "library-history"  # the group of the errors this page can meet


def _qt_trash(path: Path) -> bool:
    """Move one file to the trash of the system; False when it has none for it."""
    return bool(QFile.moveToTrash(str(path)))


def _problem(result: object) -> str:
    """What went wrong in a read or a write of the Library, with what to do."""
    if isinstance(result, AnimaMergerError):
        return str(result)  # its message already says what to do
    return t(
        "{reason}. Check that the data folder of the app exists, has free space and can be "
        "written, then try again",
        reason=str(result),
    )


_TABLE_WIDTH = 360  # the first width of the table, in pixels: room for its five columns
_DETAIL_WIDTH = 520  # the first width of the detail: its seven tabs without scroll arrows


class LibraryPage(QWidget):
    def __init__(
        self,
        context: "PageContext",
        *,
        confirm: Confirm | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._worker = context.worker
        self._settings_path = context.settings_path
        self._open_folders = context.change_library_folders
        self._send = context.send_from_library
        self._compare_epochs = context.compare_epochs
        self._picture_in_preview = context.picture_in_preview
        self.move_to_trash: Callable[[Path], bool] = _qt_trash
        self.confirm = confirm or self._ask
        self.state: LibraryState | None = None
        self._selected: tuple[Path, str] | None = None
        self._selected_file: Path | None = None
        self._folders_before: tuple[Path, ...] | None = None
        self._done_text = ""
        self._reader = BackgroundCall(self)
        self._reader.done.connect(self._on_read)
        self._writer = BackgroundCall(self)
        self._writer.done.connect(self._on_written)
        self._sources = BackgroundCall(self)  # the History, read before a trash question
        self._sources.done.connect(self._on_sources)
        self._trash_plan: TrashPlan | None = None
        self._build(context.language)
        self.refresh()

    # Building

    def _build(self, language: Callable[[], str]) -> None:
        self.status_label = plain_label(wrap=True)
        self.scan_button = QPushButton(t("Scan"))
        self.scan_button.setToolTip(
            t(
                "Read the new and changed LoRA files of the folders, in the Queue. The first scan "
                "of a few hundred files takes about a minute; later ones read only what changed."
            )
        )
        self.folders_button = QPushButton(t("Folders..."))
        self.folders_button.setToolTip(t("Add or remove the folders of the Library in Settings."))
        self.scan_button.clicked.connect(self.scan)
        self.folders_button.clicked.connect(lambda: self._open_folders())
        top = QHBoxLayout()
        top.addWidget(self.status_label, 1)
        top.addWidget(self.scan_button)
        top.addWidget(self.folders_button)
        top.addWidget(HelpButton("library.action", language))
        top.addWidget(HelpButton("library.limit.copies", language))
        self.filter_bar = LibraryFilterBar()
        self.filter_bar.changed.connect(self._fill_table)
        self.scanner = LibraryJob(self._worker, scan_end_text, self)
        self.scanner.ended.connect(self._scan_ended)
        self.civitai = LibraryJob(self._worker, civitai_end_text, self)
        self.civitai.ended.connect(self._civitai_ended)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(column_titles()))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            len(COLUMNS) - 1, QHeaderView.ResizeMode.Stretch
        )
        self.table.itemSelectionChanged.connect(self._training_changed)
        self.detail = LibraryDetailView(language)
        self.detail.file_selected.connect(self._epoch_picked)
        self.detail.choose_clicked.connect(self.choose_epoch)
        civitai_tab = self.detail.civitai_tab
        civitai_tab.look_up_clicked.connect(lambda again: self.look_up(refresh=again))
        civitai_tab.look_up_all_clicked.connect(lambda: self.look_up(every_file=True))
        civitai_tab.use_words_clicked.connect(self.use_words)
        self.detail.pictures_tab.use_in_preview.connect(self.picture_in_preview)
        self.detail.pictures_tab.cover_chosen.connect(self.choose_cover)
        self.action_bar = LibraryActions(language, parent=self)
        self.action_bar.send_clicked.connect(self.send)
        self.action_bar.compare_clicked.connect(self.compare_epochs)
        self.action_bar.trash_clicked.connect(self.trash)
        self.user_box = LibraryUserBox(language, confirm=lambda text: self.confirm(text))
        self.user_box.save_requested.connect(self.save_data)
        # Title, epoch, its buttons, the actions, then the tabs from Your data on (M5r3). It fits
        # a normal window; a short window scrolls it up and down, never sideways.
        self.detail.add_above_tabs(self.action_bar.epoch_bar)
        self.detail.add_above_tabs(self.action_bar.send_bar)
        self.detail.add_first_tab(self.user_box, t("Your data"))
        self.detail_scroll = fitting_scroll_area(self.detail)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.table)
        splitter.addWidget(self.detail_scroll)
        # The table keeps the width of its five columns; the detail takes the rest and grows
        # with the window (the divider can still be moved).
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([_TABLE_WIDTH, _DETAIL_WIDTH])
        self.message_label = plain_label(wrap=True)
        self.error_help = HelpButton(error_key(_ERRORS), language)  # beside an error only
        self.error_help.setVisible(False)
        self._read_failed = False  # the status line tells an error
        self._said_error = False  # the message line tells an error
        self.waiting_box = LibraryWaitingBox(language)
        self.waiting_box.forget_requested.connect(self.forget)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(self.filter_bar)
        layout.addWidget(self.scanner.job_box)
        layout.addWidget(self.civitai.job_box)
        layout.addWidget(splitter, 1)
        message_row = QHBoxLayout()
        message_row.addWidget(self.message_label, 1)
        message_row.addWidget(self.error_help)
        layout.addLayout(message_row)
        layout.addWidget(self.waiting_box)

    # Reading

    def refresh(self) -> None:
        """Read the folders and the index again, off the window's thread. A read started anew
        replaces the one that runs: only the latest answer arrives."""
        before = self._folders_before
        self._reader.start(lambda: (before, read_library(self._settings_path)))

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        if not self._reader.is_running() and not self._writer.is_running():
            self.refresh()  # the command, or another window, may have changed the index

    def settings_changed(self, settings: Settings) -> None:
        """`settings_saved` of the Settings page: the folders or the Civitai choice may have
        changed (the choice is taken at once, so no search starts with the old one)."""
        if self.state is not None and self._folders_before is None:
            self._folders_before = self.state.folders
        if self.state is not None:
            self.state = dataclasses.replace(
                self.state,
                civitai=settings.civitai_sites,
                image_limit=IMAGE_LEVELS[settings.civitai_image_limit],
            )
            self._update_buttons()
        self.refresh()

    def _on_read(self, result: object) -> None:
        before: tuple[Path, ...] | None = None
        if isinstance(result, tuple):
            before, result = result
        self._folders_before = None
        if not isinstance(result, LibraryState):
            # in the status line: the message line may still say how a scan ended
            self.status_label.setText(
                t("The Library could not be read: {reason}", reason=_problem(result))
            )
            self.status_label.setStyleSheet(ERROR_STYLE)
            self._read_failed = True
            self._show_error_help()
            return
        self._show_state(result)
        if before is not None and first_scan_wanted(before, result):
            self.scan()

    def _show_state(self, state: LibraryState) -> None:
        self.state = state
        self.detail.copies = state.copies
        self.status_label.setText("\n".join(status_lines(state)))
        self.status_label.setStyleSheet("")
        self._read_failed = False
        self._show_error_help()
        self.waiting_box.show_entries(waiting_entries(state.index))
        self._fill_table()
        self._update_buttons()

    def shown_runs(self) -> tuple[Run, ...]:
        return () if self.state is None else filtered(self.state.runs, self.filter_bar.filters())

    def _fill_table(self) -> None:
        rows = table_rows(self.shown_runs(), None if self.state is None else self.state.copies)
        self.table.blockSignals(True)
        self.table.clearSelection()  # rows may have moved: only the selected training is marked
        self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            for column, text in enumerate(row.cells):
                shown = text
                if column == 0 and row.marks:
                    shown = f"{text} [{', '.join(row.marks)}]"
                item = QTableWidgetItem(shown)
                item.setData(_KEY_ROLE, row.key)
                self.table.setItem(index, column, item)
            if row.key == self._selected:
                self.table.selectRow(index)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        self._show_training()

    # Selection

    def selected_run(self) -> Run | None:
        if self.state is None or self._selected is None:
            return None
        return next(
            (run for run in self.state.runs if (run.folder, run.name) == self._selected), None
        )

    def _training_changed(self) -> None:
        items = self.table.selectedItems()
        key = items[0].data(_KEY_ROLE) if items else None  # every cell of a row has it
        if key == self._selected:
            return
        if self.user_box.is_dirty() and not self.confirm(
            t("Your changes to this training are not saved. Drop them?")
        ):
            self._select_row(self._selected)  # the form keeps what was typed
            return
        self.user_box.show_for(None, None, None)  # the user chose to drop the changes
        self._selected = key
        self._selected_file = None
        self._show_training()

    def _select_row(self, key: tuple[Path, str] | None) -> None:
        self.table.blockSignals(True)
        self.table.clearSelection()
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(_KEY_ROLE) == key:
                self.table.selectRow(row)
        self.table.blockSignals(False)

    def _show_training(self) -> None:
        run = self.selected_run()
        self.detail.blockSignals(True)
        self.detail.show_run(run, self._selected_file, self._pictures(run))
        self.detail.blockSignals(False)
        self._file_changed(self.detail.selected_path())

    def _pictures(self, run: Run | None) -> tuple[FoundPicture, ...]:
        if run is None or self.state is None:
            return ()
        state = self.state
        return run_pictures(state.index, run, state.images_root, state.image_limit)

    def _epoch_picked(self, path: object) -> None:
        """The user selected another epoch: ask before it drops changes of the file alone."""
        run, facts = self.selected_run(), self.detail.selected_facts()
        if self.user_box.would_drop_edits(run, facts) and not self.confirm(
            t("Your changes to this file are not saved. Drop them?")
        ):
            self.detail.blockSignals(True)
            self.detail.show_run(run, self._selected_file, self._pictures(run))  # keeps the form
            self.detail.blockSignals(False)
            self.detail.show_first_tab()  # Your data, where the kept changes are
            return
        if self.user_box.would_drop_edits(run, facts):
            self.user_box.show_for(None, None, None)
        self._file_changed(path)

    def _file_changed(self, path: object) -> None:
        run = self.selected_run()
        facts = self.detail.selected_facts()
        self._selected_file = path if isinstance(path, Path) else None
        record = None
        if self.state is not None and facts is not None:
            record = file_record_of(self.state.index, facts.path)
        self.user_box.show_for(run, facts, record)
        self._show_actions()

    def _show_actions(self) -> None:
        """The actions of the selected epoch; the trash ones off while the History is read."""
        self.action_bar.show_for(self.selected_run(), self.detail.selected_facts())
        if self._sources.is_running():
            self.action_bar.trash_button.setEnabled(False)
            self.action_bar.keep_only_button.setEnabled(False)
        self._update_buttons()

    def _show_civitai(self) -> None:
        facts, state = self.detail.selected_facts(), self.state
        answers = () if state is None or facts is None else civitai_of(state.index, facts.sha256)
        view = civitai_view(answers, "off" if state is None else state.civitai, facts)
        busy = self._is_busy() or self.civitai.is_running()
        self.detail.civitai_tab.show_view(view, busy=busy)

    # Writing

    def _can_write(self) -> bool:
        """Whether a change can be written now; says why not when a scan runs."""
        if self.scanner.is_running():
            self._say(
                t(
                    "Wait for the scan to end, then try again: the scan writes the Library when "
                    "it ends, and your change could be lost. What you typed stays in the form."
                ),
                error=True,
            )
            return False
        if self._sources.is_running():
            self._say(
                t(
                    "Wait until the History is read for the trash question, then try again. "
                    "What you typed stays in the form."
                ),
                error=True,
            )
            return False
        return self.state is not None and not self._writer.is_running()

    def save_data(self, form: UserForm, only_this_file: bool) -> None:
        state, facts = self.state, self.detail.selected_facts()
        if state is None or facts is None or not self._can_write():
            return
        self.user_box.set_saving(True)
        self._write(
            lambda: save_form(state.index_path, facts.path, form, only_this_file, sha256_of_file),
            t("Saved."),
        )

    def choose_epoch(self, path: object, chosen: bool) -> None:
        state = self.state
        if state is None or not isinstance(path, Path) or not self._can_write():
            return
        done = t("The chosen epoch is saved.") if chosen else t("The last epoch is shown again.")
        self._write(
            lambda: set_choice(state.index_path, path, chosen=chosen, hash_file=sha256_of_file),
            done,
        )

    def choose_cover(self, picture: object) -> None:
        """Save `picture` as the cover of the selected training; None forgets the choice."""
        state, path = self.state, self.detail.selected_path()
        if state is None or path is None or not self._can_write():
            return
        cover = picture if isinstance(picture, Path) else None
        done = t("The cover is saved.") if cover is not None else t("The automatic cover is back.")
        self._write(
            lambda: set_cover(
                state.index_path,
                path,
                cover,
                hash_file=sha256_of_file,
                image_limit=state.image_limit,
            ),
            done,
        )

    def forget(self, place: object) -> None:
        state = self.state
        if state is None or not self._can_write():
            return
        where = place if isinstance(place, Path) else None
        question = (
            t("Forget every waiting record of your data? This cannot be undone.")
            if where is None
            else t("Forget your waiting data of {place}? This cannot be undone.", place=str(where))
        )
        if self.confirm(question):
            self._write(lambda: forget_waiting(state.index_path, where)[0], t("Forgotten."))

    # Other pages and the trash

    def send(self, target: SendTarget, path: Path) -> None:
        """Hand the epoch to another page; say why when it cannot take it."""
        problem = self._send(target, path)
        if problem:
            self._say(problem, error=True)

    def compare_epochs(self, paths: tuple[Path, ...]) -> None:
        """Hand the epochs of the training to the Compatibility page; say why when it cannot."""
        problem = self._compare_epochs(paths)
        if problem:
            self._say(problem, error=True)

    def picture_in_preview(self, path: Path) -> None:
        """Fill the Preview page with the settings of the picture at `path`; say why not."""
        problem = self._picture_in_preview(path)
        if problem:
            self._say(problem, error=True)

    def trash(self, path: Path, keep_only: bool) -> None:
        """Move the epoch at `path` (or, `keep_only`, every other one) to the trash, after a
        question; the chosen epoch stays."""
        state, run = self.state, self.selected_run()
        if state is None or run is None or self._sources.is_running() or not self._can_write():
            return
        plan = trash_plan(state.index, run, others_of(run, path) if keep_only else (path,))
        if not plan.files:
            self._say(nothing_text(plan), error=True)
            return
        files = tuple(KnownFile(item.path, item.sha256) for item in plan.files)
        settings_path = self._settings_path
        self._trash_plan = plan
        self._sources.start(lambda: read_uses(settings_path, files))
        self._say(t("Reading the History, to see whether these files made other files..."))
        self._show_actions()

    def is_checking_trash(self) -> bool:
        """Whether the History is read before a trash question."""
        return self._sources.is_running()

    def _on_sources(self, result: object) -> None:
        plan, self._trash_plan = self._trash_plan, None
        self._say("")
        self._show_actions()
        if plan is None or self.state is None or not self._can_write():
            return
        listed = {item.path for item in self.state.index.files}
        if any(item.path not in listed for item in plan.files):
            self._say(
                t(
                    "The Library changed while the History was read (a scan, or new folders): "
                    "nothing was moved. Select the epoch and press the button again."
                ),
                error=True,
            )
            return
        read = result if isinstance(result, SourcesRead) else SourcesRead((), _problem(result))
        if not self.confirm(trash_question(plan, uses_lines(read))):
            return
        paths = tuple(item.path for item in plan.files)
        trash, index_path = self.move_to_trash, self.state.index_path
        self._write(lambda: trash_files(index_path, paths, trash), "")

    def _write(self, function: Callable[[], object], done_text: str) -> None:
        self._done_text = done_text
        self._writer.start(function)
        self._update_buttons()

    def _on_written(self, result: object) -> None:
        self.user_box.set_saving(False)
        self._update_buttons()
        if isinstance(result, TrashOutcome):
            self._trashed(result)
        elif not isinstance(result, LibraryIndex) or self.state is None:
            self._say(t("Nothing was saved: {reason}", reason=_problem(result)), error=True)
        else:
            self._say(self._done_text)
            self._show_state(self.state.with_index(result))
        if self._reader.is_running():
            self.refresh()  # the read that runs may have started before this write

    def _trashed(self, outcome: TrashOutcome) -> None:
        text, error = trash_end_text(outcome)
        self._say(text, error=error)
        if outcome.index is not None and self.state is not None:
            self._show_state(self.state.with_index(outcome.index))

    # Scan

    def scan(self) -> None:
        if self.scanner.is_running() or self.state is None or not self.state.folders:
            return
        if self.civitai.is_running():
            self._say(t("Wait for the Civitai search to end, then press Scan."), error=True)
            return
        if self._writer.is_running():
            self._say(t("Wait until your change is saved, then press Scan."), error=True)
            return
        problem = self.scanner.start(scan_job())
        self._say(problem, error=bool(problem))
        self._update_buttons()

    def cancel_scan(self) -> None:
        self.scanner.cancel()

    def is_scanning(self) -> bool:
        return self.scanner.is_running()

    def _scan_ended(self, text: str, error: bool) -> None:
        self._say(text, error=error)
        self._update_buttons()
        self.refresh()

    # Civitai

    def look_up(self, *, refresh: bool = False, every_file: bool = False) -> None:
        """Ask Civitai about the selected epoch (or every file), in the Queue."""
        facts, state = self.detail.selected_facts(), self.state
        if state is None or state.civitai == "off" or self.civitai.is_running():
            return
        if self._is_busy():
            self._say(t("Wait for the scan or the save to end, then try again."), error=True)
            return
        if facts is None and not every_file:
            return
        path = None if every_file or facts is None else facts.path
        problem = self.civitai.start(civitai_job(path, refresh=refresh))
        self._say(problem, error=bool(problem))
        self._update_buttons()

    def is_looking_up(self) -> bool:
        return self.civitai.is_running()

    def _civitai_ended(self, text: str, error: bool) -> None:
        self._say(text, error=error)
        self._update_buttons()
        self.refresh()

    def use_words(self, words: object) -> None:
        """Make the trigger words of Civitai those of the selected training, after a question."""
        state, facts = self.state, self.detail.selected_facts()
        if state is None or facts is None or not isinstance(words, tuple) or not words:
            return
        if not self._can_write():
            return
        question = t(
            "Make these the trigger words of the training (they replace yours)?\n{words}",
            words=", ".join(str(word) for word in words),
        )
        if self.user_box.is_dirty():
            question += "\n" + t("What you typed in Your data and did not save is dropped.")
        if self.confirm(question):
            self.user_box.show_for(None, None, None)  # the form shows the words written
            chosen = tuple(str(word) for word in words)
            self._write(
                lambda: use_civitai_words(state.index_path, facts.path, chosen, sha256_of_file),
                t("The trigger words of Civitai are saved for this training."),
            )

    # Small parts

    def _is_busy(self) -> bool:
        return self.scanner.is_running() or self._writer.is_running() or self._sources.is_running()

    def _update_buttons(self) -> None:
        has_folders = self.state is not None and bool(self.state.folders)
        busy = self._is_busy() or self.civitai.is_running()
        self.scan_button.setEnabled(has_folders and not busy)
        self._show_civitai()

    def _say(self, text: str, *, error: bool = False) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if error else "")
        self._said_error = error
        self._show_error_help()

    def _show_error_help(self) -> None:
        """The ? of the errors, while the status or the message line tells one."""
        self.error_help.setVisible(self._read_failed or self._said_error)

    def _ask(self, text: str) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(t("LoRA Library"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes
