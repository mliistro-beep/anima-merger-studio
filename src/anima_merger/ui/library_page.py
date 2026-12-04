"""The LoRA Library page: your LoRA files by training, with their facts and your data.

What the page shows is read off the window's thread (`viewmodel.library_state.read_library`) when
it is built, shown, after a scan and after a change of the folders in Settings. The scan is a job
of the Queue (`library scan`), with its progress and Cancel here; the page starts one by itself
only right after the first folder is added. Your data (type, trigger words, tags, note, chosen
epoch) and forgetting waiting data are written off the thread too: each reads `library.json`
again just before it writes, so a scan that runs meanwhile loses nothing. No LoRA file is ever
changed. Before a change of selection drops what you typed and did not save, the page asks.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtGui import QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.hashing import sha256_of_file
from anima_merger.i18n import t
from anima_merger.jobs.queue import JobSnapshot
from anima_merger.library.model import LibraryIndex
from anima_merger.library.runs import Run, file_record_of
from anima_merger.runtime.settings import Settings
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.library_detail_view import LibraryDetailView
from anima_merger.ui.library_user_box import LibraryUserBox
from anima_merger.ui.library_waiting import LibraryWaitingBox
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.job_progress import JobProgress, snapshot_of
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.library_edit import (
    UserForm,
    forget_waiting,
    save_form,
    set_choice,
    waiting_entries,
)
from anima_merger.viewmodel.library_folders import scan_end_text, scan_job
from anima_merger.viewmodel.library_state import (
    LibraryState,
    first_scan_wanted,
    read_library,
    status_lines,
)
from anima_merger.viewmodel.library_table import (
    BLOCK_CHOICES,
    COLUMNS,
    FORMAT_CHOICES,
    TYPE_CHOICES,
    Filters,
    column_titles,
    filtered,
    table_rows,
)

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_KEY_ROLE = Qt.ItemDataRole.UserRole

type Confirm = Callable[[str], bool]


def _combo(name: str, choices: tuple[tuple[str, object], ...]) -> QComboBox:
    combo = QComboBox()
    combo.setAccessibleName(name)
    for label, value in choices:
        combo.addItem(t(label), value)  # a format name has no translation: it stays
    return combo


def _problem(result: object) -> str:
    """What went wrong in a read or a write of the Library, with what to do."""
    if isinstance(result, AnimaMergerError):
        return str(result)  # its message already says what to do
    return t(
        "{reason}. Check that the data folder of the app exists, has free space and can be "
        "written, then try again",
        reason=str(result),
    )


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
        self.confirm = confirm or self._ask
        self.state: LibraryState | None = None
        self._scan_id: int | None = None
        self._selected: tuple[Path, str] | None = None
        self._selected_file: Path | None = None
        self._folders_before: tuple[Path, ...] | None = None
        self._done_text = ""
        self._reader = BackgroundCall(self)
        self._reader.done.connect(self._on_read)
        self._writer = BackgroundCall(self)
        self._writer.done.connect(self._on_written)
        self._build(context.language)
        self._worker.snapshots_changed.connect(self._on_snapshots)
        self._worker.outcome.connect(self._on_outcome)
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
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText(t("Search names, trigger words, tags, notes"))
        self.search_edit.setAccessibleName(t("Search"))
        self.search_edit.setClearButtonEnabled(True)
        self.type_combo = _combo(t("Type"), TYPE_CHOICES)
        self.blocks_combo = _combo(t("Generation"), BLOCK_CHOICES)
        self.format_combo = _combo(t("Format"), FORMAT_CHOICES)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText(t("Only in this folder"))
        self.folder_edit.setAccessibleName(t("Folder"))
        self.search_edit.textChanged.connect(lambda _text: self._fill_table())
        self.folder_edit.textChanged.connect(lambda _text: self._fill_table())
        for combo in (self.type_combo, self.blocks_combo, self.format_combo):
            combo.currentIndexChanged.connect(lambda _index: self._fill_table())
        filters = QHBoxLayout()
        filters.addWidget(self.search_edit, 2)
        for widget in (self.type_combo, self.blocks_combo, self.format_combo):
            filters.addWidget(widget)
        filters.addWidget(self.folder_edit, 1)
        self.job_box = JobProgress()
        self.job_box.cancel_clicked.connect(self.cancel_scan)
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
        self.user_box = LibraryUserBox(language, confirm=lambda text: self.confirm(text))
        self.user_box.save_requested.connect(self.save_data)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(self.detail, 1)
        right_layout.addWidget(self.user_box)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.table)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        self.message_label = plain_label(wrap=True)
        self.waiting_box = LibraryWaitingBox(language)
        self.waiting_box.forget_requested.connect(self.forget)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addLayout(filters)
        layout.addWidget(self.job_box)
        layout.addWidget(splitter, 1)
        layout.addWidget(self.message_label)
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

    def settings_changed(self, _settings: Settings) -> None:
        """`settings_saved` of the Settings page: the folders may have changed."""
        if self.state is not None and self._folders_before is None:
            self._folders_before = self.state.folders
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
            return
        self._show_state(result)
        if before is not None and first_scan_wanted(before, result):
            self.scan()

    def _show_state(self, state: LibraryState) -> None:
        self.state = state
        self.status_label.setText("\n".join(status_lines(state)))
        self.status_label.setStyleSheet("")
        self.waiting_box.show_entries(waiting_entries(state.index))
        self._fill_table()
        self._update_buttons()

    def _filters(self) -> Filters:
        return Filters(
            text=self.search_edit.text(),
            lora_type=self.type_combo.currentData(),
            blocks=self.blocks_combo.currentData(),
            file_format=self.format_combo.currentData(),
            folder=self.folder_edit.text(),
        )

    def shown_runs(self) -> tuple[Run, ...]:
        return () if self.state is None else filtered(self.state.runs, self._filters())

    def _fill_table(self) -> None:
        rows = table_rows(self.shown_runs())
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
        self.detail.show_run(run, self._selected_file)
        self.detail.blockSignals(False)
        self._file_changed(self.detail.selected_path())

    def _epoch_picked(self, path: object) -> None:
        """The user selected another epoch: ask before it drops changes of the file alone."""
        run, facts = self.selected_run(), self.detail.selected_facts()
        if self.user_box.would_drop_edits(run, facts) and not self.confirm(
            t("Your changes to this file are not saved. Drop them?")
        ):
            self.detail.blockSignals(True)
            self.detail.show_run(run, self._selected_file)  # the form keeps what was typed
            self.detail.blockSignals(False)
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
        self._update_buttons()

    # Writing

    def _can_write(self) -> bool:
        """Whether a change can be written now; says why not when a scan runs."""
        if self._scan_id is not None:
            self._say(
                t(
                    "Wait for the scan to end, then try again: the scan writes the Library when "
                    "it ends, and your change could be lost. What you typed stays in the form."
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

    def _write(self, function: Callable[[], object], done_text: str) -> None:
        self._done_text = done_text
        self._writer.start(function)

    def _on_written(self, result: object) -> None:
        self.user_box.set_saving(False)
        if not isinstance(result, LibraryIndex) or self.state is None:
            self._say(t("Nothing was saved: {reason}", reason=_problem(result)), error=True)
            return
        self._say(self._done_text)
        self._show_state(self.state.with_index(result))
        if self._reader.is_running():
            self.refresh()  # the read that runs may have started before this write

    # Scan

    def scan(self) -> None:
        if self._scan_id is not None or self.state is None or not self.state.folders:
            return
        try:
            job = self._worker.submit(scan_job())
        except WorkerClosed as exc:
            self._say(str(exc), error=True)
            return
        self._scan_id = job.job_id
        self._say("")
        self.job_box.show_job(job)
        self._update_buttons()

    def cancel_scan(self) -> None:
        if self._scan_id is not None:
            self._worker.cancel(self._scan_id)

    def is_scanning(self) -> bool:
        return self._scan_id is not None

    def _on_snapshots(self, snapshots: object) -> None:
        job = snapshot_of(snapshots, self._scan_id)
        if job is not None:
            self.job_box.show_job(job)

    def _on_outcome(self, job: JobSnapshot) -> None:
        if job.job_id != self._scan_id:
            return
        self._scan_id = None
        self.job_box.show_job(None)
        text, error = scan_end_text(job)
        self._say(text, error=error)
        self._update_buttons()
        self.refresh()

    # Small parts

    def _update_buttons(self) -> None:
        has_folders = self.state is not None and bool(self.state.folders)
        self.scan_button.setEnabled(has_folders and self._scan_id is None)

    def _say(self, text: str, *, error: bool = False) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if error else "")

    def _ask(self, text: str) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(t("LoRA Library"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes
