"""The History page: the operations the app ran, newest first, with search, filters and detail.

The journal (`history.jsonl`) is written by the commands themselves when they end, from this
window's Queue or from a terminal; the page only reads it, off the window's thread, when it is
built, shown, after a job of the Queue ends and with Refresh. The detail of an entry looks at the
disk (which files are still there, what can be loaded or resumed) and its picture is read off
the thread too. Remove from the History takes the selected entries out of the list after one
question; the files are never touched. Load into the page hands the model the entry wrote to the
page of its operation (no question: nothing runs); Resume queues the same run again after a
question that says how many images are missing, then shows the Queue. Add files... adds models
and pictures made before the History, or by other programs (`history_add`, off the thread); Use
in the Preview fills the Preview page with the settings of the picture of the entry.
"""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Final

from PySide6.QtCore import QItemSelectionModel, Qt
from PySide6.QtGui import QImage, QShowEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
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
from anima_merger.guide.error_groups import error_key
from anima_merger.history.model import HistoryEntry
from anima_merger.i18n import N_, t, tn
from anima_merger.jobs.spec import InvalidJobSpec
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.history_detail_view import PICTURE_SIDE, HistoryDetailView
from anima_merger.ui.history_filters import HistoryFilterBar
from anima_merger.ui.job_worker import WorkerClosed
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE, WARNING_STYLE
from anima_merger.ui.widgets.thumbnail import thumbnail_image
from anima_merger.viewmodel.history_add import AddReport, add_to_history, added_text
from anima_merger.viewmodel.history_detail import HistoryDetail, detail_of
from anima_merger.viewmodel.history_resume import (
    GridResume,
    resume_job,
    resume_question,
)
from anima_merger.viewmodel.history_state import (
    HistoryState,
    note_lines,
    read_history,
    remove_entries,
)
from anima_merger.viewmodel.history_table import (
    COLUMNS,
    column_titles,
    command_choices,
    empty_text,
    filtered,
    table_rows,
)

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_ID_ROLE = Qt.ItemDataRole.UserRole
_ADD_FILTER: Final = N_("Models and pictures (*.safetensors *.png)")

type Confirm = Callable[[str], bool]
type ChooseFiles = Callable[[], list[Path]]

_ERRORS = "library-history"  # the group of the errors this page can meet


def _problem(result: object) -> str:
    """What went wrong in a read or a write of the History, with what to do."""
    if isinstance(result, AnimaMergerError):
        return str(result)  # its message already says what to do
    return t(
        "{reason}. Check that the data folder of the app exists and can be read and written, "
        "then press Refresh",
        reason=str(result) or type(result).__name__,
    )


class HistoryPage(QWidget):
    def __init__(
        self,
        context: "PageContext",
        *,
        confirm: Confirm | None = None,
        choose_files: ChooseFiles | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.choose_files = choose_files or self._choose_files
        self._worker = context.worker
        self._settings_path = context.settings_path
        self._load_from_history = context.load_from_history
        self._show_page = context.show_page
        self._picture_in_preview = context.picture_in_preview
        self.confirm = confirm or self._ask
        self.state: HistoryState | None = None
        self._shown: tuple[HistoryEntry, ...] = ()
        self._selected: tuple[str, ...] = ()
        self._pending_error = ""  # a failed removal, told after the list is read again
        self._pending_note = ""  # what Add files... did, told after the list is read again
        self._reader = BackgroundCall(self)
        self._reader.done.connect(self._on_read)
        self._detailer = BackgroundCall(self)
        self._detailer.done.connect(self._on_detail)
        self._picturer = BackgroundCall(self)
        self._picturer.done.connect(self._on_picture)
        self._writer = BackgroundCall(self)
        self._writer.done.connect(self._on_written)
        self._adder = BackgroundCall(self)
        self._adder.done.connect(self._on_added)
        self._build(context.language)
        self._worker.outcome.connect(self._on_job_outcome)
        self.refresh()

    # Building

    def _build(self, language: Callable[[], str]) -> None:
        self.refresh_button = QPushButton(t("Refresh"))
        self.refresh_button.setToolTip(
            t("Read the History again (it is read by itself when a job of the Queue ends).")
        )
        self.refresh_button.clicked.connect(self.refresh)
        self.filter_bar = HistoryFilterBar()
        self.filter_bar.changed.connect(self._fill_table)
        self.add_button = QPushButton(t("Add files..."))
        self.add_button.setToolTip(
            t(
                "Add models and pictures made before the History, or by other programs: a "
                ".safetensors with a recipe of this app, or a PNG with its settings. Nothing runs."
            )
        )
        self.add_button.clicked.connect(self.add_files)
        top = QHBoxLayout()
        top.addWidget(self.filter_bar, 1)
        top.addWidget(self.refresh_button)
        top.addWidget(HelpButton("history.action", language))
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(list(column_titles()))
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(
            len(COLUMNS) - 1, QHeaderView.ResizeMode.Stretch
        )
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.detail = HistoryDetailView(language)
        self.detail.load_clicked.connect(self.load_into_page)
        self.detail.resume_clicked.connect(self.resume)
        self.detail.picture_clicked.connect(self.use_picture)
        self.remove_button = QPushButton(t("Remove from the History"))
        self.remove_button.setToolTip(
            t(
                "Take the selected entries out of the History. The files they wrote and read are "
                "not touched."
            )
        )
        self.remove_button.clicked.connect(self.remove)
        remove_row = QHBoxLayout()
        remove_row.addWidget(self.remove_button)
        remove_row.addStretch(1)
        remove_row.addWidget(HelpButton("history.limit.remove", language))
        add_row = QHBoxLayout()
        add_row.addWidget(self.add_button)
        add_row.addStretch(1)
        add_row.addWidget(HelpButton("history.limit.added", language))
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(self.detail, 1)
        right_layout.addLayout(remove_row)
        right_layout.addLayout(add_row)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(right)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self.table)
        splitter.addWidget(scroll)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        self.message_label = plain_label(wrap=True)
        self.error_help = HelpButton(error_key(_ERRORS), language)  # beside an error only
        self.error_help.setVisible(False)
        self.note_label = plain_label(wrap=True)
        self.note_label.setStyleSheet(WARNING_STYLE)
        layout = QVBoxLayout(self)
        layout.addLayout(top)
        layout.addWidget(splitter, 1)
        message_row = QHBoxLayout()
        message_row.addWidget(self.message_label, 1)
        message_row.addWidget(self.error_help)
        layout.addLayout(message_row)
        layout.addWidget(self.note_label)
        self._update_buttons()

    # Reading

    def refresh(self) -> None:
        """Read the journal again, off the window's thread; only the latest answer counts."""
        self._reader.start(lambda: read_history(self._settings_path))

    def _on_job_outcome(self, _job: object) -> None:
        self.refresh()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        if not self._reader.is_running() and not self._writer.is_running():
            self.refresh()  # a terminal may have run an operation meanwhile

    def is_busy(self) -> bool:
        calls = (self._reader, self._detailer, self._picturer, self._writer, self._adder)
        return any(call.is_running() for call in calls)

    def _on_read(self, result: object) -> None:
        if not isinstance(result, HistoryState):
            self.state = None
            self._pending_error = ""
            self._pending_note = ""
            self.note_label.clear()
            self.filter_bar.set_commands(command_choices(()))
            self._fill_table()
            self._show_error(t("The History could not be read: {reason}", reason=_problem(result)))
            return
        self.state = result
        self.note_label.setText("\n".join(note_lines(result)))
        self.filter_bar.set_commands(command_choices(result.entries))
        self._fill_table()
        if self._pending_error:
            self._show_error(self._pending_error)
            self._pending_error = ""
        elif self._pending_note:
            self.error_help.setVisible(False)
            self.message_label.setText(self._pending_note)
        self._pending_note = ""

    def _fill_table(self) -> None:
        entries = () if self.state is None else self.state.entries
        self._shown = filtered(entries, self.filter_bar.query())
        rows = table_rows(self._shown)
        self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(rows))
        keep = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for index, row in enumerate(rows):
            for column, text in enumerate(row.cells):
                item = QTableWidgetItem(text)
                item.setData(_ID_ROLE, row.entry_id)
                self.table.setItem(index, column, item)
            if row.entry_id in self._selected:  # selectRow would drop the other selected rows
                self.table.selectionModel().select(self.table.model().index(index, 0), keep)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        self.message_label.setStyleSheet("")
        self.error_help.setVisible(False)
        self.message_label.setText(empty_text(total=len(entries), shown=len(rows)))
        self._selection_changed()

    def row_id(self, row: int) -> str:
        item = self.table.item(row, 0)
        return "" if item is None else str(item.data(_ID_ROLE))

    # Selection and detail

    def selected_ids(self) -> tuple[str, ...]:
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        return tuple(self.row_id(row) for row in rows)

    def _selection_changed(self) -> None:
        ids = self.selected_ids()
        changed = ids != self._selected
        self._selected = ids
        self._update_buttons()
        if not changed:
            return
        self._detailer.forget()
        self._picturer.forget()
        entry = self._entry(ids[0]) if len(ids) == 1 else None
        self.detail.show_detail(None)
        if entry is not None:
            self._detailer.start(lambda: detail_of(entry))

    def _entry(self, entry_id: str) -> HistoryEntry | None:
        return next((entry for entry in self._shown if entry.id == entry_id), None)

    def _on_detail(self, result: object) -> None:
        if not isinstance(result, HistoryDetail):
            self._show_error(t("The detail could not be shown: {reason}", reason=_problem(result)))
            return
        if self._selected != (result.entry.id,):
            return  # the selection changed meanwhile
        self.detail.show_detail(result)
        picture = result.picture
        if picture is not None:
            self._picturer.start(lambda: thumbnail_image(picture, PICTURE_SIDE))

    def _on_picture(self, result: object) -> None:
        if isinstance(result, QImage) and len(self._selected) == 1:
            self.detail.show_picture(result)

    # Doing it again

    def load_into_page(self) -> None:
        """Load the model the selected entry wrote into the page of its operation."""
        detail = self.detail.detail()
        if detail is None or detail.load is None:
            return
        problem = self._load_from_history(detail.entry.command, detail.load)
        if problem:
            self._show_error(problem)

    def resume(self) -> None:
        """Queue the run of the selected entry again, after a question, and show the Queue."""
        detail = self.detail.detail()
        resume = None if detail is None else detail.resume
        if not isinstance(resume, GridResume) or not self.confirm(resume_question(resume)):
            return
        try:
            self._worker.submit(resume_job(resume))
        except (WorkerClosed, InvalidJobSpec) as problem:
            self._show_error(t("The run could not be queued: {reason}", reason=str(problem)))
            return
        self.detail.mark_queued()  # a second press would queue the same run again
        self._show_page("queue")

    def use_picture(self) -> None:
        """Fill the Preview page with the settings of the picture of the selected entry."""
        detail = self.detail.detail()
        if detail is None or detail.picture is None:
            return
        problem = self._picture_in_preview(detail.picture)
        if problem:
            self._show_error(problem)

    # Adding

    def add_files(self) -> None:
        """Ask for models and pictures, then add them to the History off the window's thread."""
        if self._adder.is_running():
            return
        chosen = tuple(self.choose_files())
        if not chosen:
            return
        settings_path = self._settings_path
        self._adder.start(lambda: add_to_history(settings_path, chosen))
        self.add_button.setEnabled(False)

    def _on_added(self, result: object) -> None:
        self.add_button.setEnabled(True)
        if not isinstance(result, AddReport):
            self._pending_error = t(
                "The files could not be added: {reason} Files chosen before the problem may "
                "have been added: the list shows them.",
                reason=_problem(result),
            )
        else:
            text = " ".join(
                part for part in (added_text(result.outcomes), result.library_problem) if part
            )
            if any(outcome.status == "refused" for outcome in result.outcomes):
                self._pending_error = text
            else:
                self._pending_note = text
        self.refresh()

    def _choose_files(self) -> list[Path]:
        chosen, _ = QFileDialog.getOpenFileNames(self, t("Add files"), "", t(_ADD_FILTER))
        return [Path(name) for name in chosen]

    # Removing

    def remove(self) -> None:
        ids, state = self.selected_ids(), self.state
        if not ids or state is None or self._writer.is_running():
            return
        question = tn(
            "Remove {count} entry from the History? The files are not touched: only the entry "
            "leaves the list.",
            "Remove {count} entries from the History? The files are not touched: only the "
            "entries leave the list.",
            len(ids),
        )
        if not self.confirm(question):
            return
        path = state.path
        self._writer.start(lambda: remove_entries(path, ids))
        self._update_buttons()

    def _on_written(self, result: object) -> None:
        self._update_buttons()
        if result is not None:
            # some entries may be gone already: the list is read again, then the error is told
            self._pending_error = t(
                "The entries could not be removed: {reason}", reason=_problem(result)
            )
        self.refresh()

    def _show_error(self, text: str) -> None:
        self.message_label.setStyleSheet(ERROR_STYLE)
        self.message_label.setText(text)
        self.error_help.setVisible(True)

    def _update_buttons(self) -> None:
        self.remove_button.setEnabled(bool(self._selected) and not self._writer.is_running())

    def _ask(self, text: str) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(t("History"))
        box.setIcon(QMessageBox.Icon.Question)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(text)
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        return box.exec() == QMessageBox.StandardButton.Yes
