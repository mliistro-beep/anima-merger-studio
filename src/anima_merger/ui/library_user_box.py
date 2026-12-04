"""Your data on a training of the Library page: type, trigger words, tags and note.

The box shows what is saved for the training, or, with "Only this file", for the selected epoch
alone (an empty field there means: the value of the training). Save asks the page to write the
form (`save_requested(form, only_this_file)`); Revert puts back what is saved. While the form
differs from what is saved it says so, and `is_dirty` lets the page ask before dropping it.
"""

from collections.abc import Callable

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QWidget,
)

from anima_merger.i18n import t
from anima_merger.library.model import LORA_TYPES, FileFacts, FileRecord
from anima_merger.library.runs import Run
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import WARNING_STYLE
from anima_merger.viewmodel.library_edit import UserForm, form_for, proposed_text
from anima_merger.viewmodel.library_table import type_name


def _with_help(widget: QWidget, key: str, language: Callable[[], str]) -> QHBoxLayout:
    row = QHBoxLayout()
    row.addWidget(widget, 1)
    row.addWidget(HelpButton(key, language))
    return row


class LibraryUserBox(QGroupBox):
    save_requested = Signal(object, bool)  # UserForm, only this file

    def __init__(
        self,
        language: Callable[[], str],
        *,
        confirm: Callable[[str], bool] = lambda text: True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(t("Your data"), parent)
        self._confirm = confirm
        self._run: Run | None = None
        self._facts: FileFacts | None = None
        self._record: FileRecord | None = None
        self._saved = UserForm()
        self.type_combo = QComboBox()
        self.type_combo.setAccessibleName(t("Type"))
        self.type_combo.addItem(t("Not chosen"), None)
        for kind in LORA_TYPES:
            self.type_combo.addItem(type_name(kind), kind)
        self.proposed_check = QCheckBox(t("Use the proposed words"))
        self.proposed_check.setToolTip(
            t("Use the trigger words proposed from the captions and the names of the file.")
        )
        self.triggers_edit = QLineEdit()
        self.triggers_edit.setAccessibleName(t("Trigger words"))
        self.triggers_edit.setToolTip(
            t("The words that call the LoRA in a prompt, separated by commas.")
        )
        self.tags_edit = QLineEdit()
        self.tags_edit.setAccessibleName(t("Your tags"))
        self.tags_edit.setToolTip(t("Your own tags, separated by commas, to find it later."))
        self.note_edit = QPlainTextEdit()
        self.note_edit.setAccessibleName(t("Note"))
        self.note_edit.setMaximumHeight(80)
        self.only_file_check = QCheckBox(t("Only this file"))
        self.only_file_check.setToolTip(
            t(
                "Write on the selected epoch alone, not on its whole training. Its values win "
                "over those of the training; an empty field takes the value of the training."
            )
        )
        self.save_button = QPushButton(t("Save"))
        self.revert_button = QPushButton(t("Revert"))
        self.revert_button.setToolTip(t("Put back what is saved."))
        self.state_label = plain_label(wrap=True)
        self.proposed_check.toggled.connect(self._proposed_toggled)
        self.only_file_check.toggled.connect(self._only_file_toggled)
        for edit in (self.triggers_edit, self.tags_edit):
            edit.textChanged.connect(lambda _text: self._update_state())
        self.note_edit.textChanged.connect(self._update_state)
        self.type_combo.currentIndexChanged.connect(lambda _i: self._update_state())
        self.save_button.clicked.connect(self._save)
        self.revert_button.clicked.connect(self._load_saved)
        triggers = QHBoxLayout()
        triggers.addWidget(self.triggers_edit, 1)
        triggers.addWidget(self.proposed_check)
        triggers.addWidget(HelpButton("library.limit.triggers", language))
        buttons = QHBoxLayout()
        buttons.addWidget(self.only_file_check)
        buttons.addWidget(HelpButton("library.limit.only-this-file", language))
        buttons.addStretch(1)
        buttons.addWidget(self.state_label)
        buttons.addWidget(self.revert_button)
        buttons.addWidget(self.save_button)
        form = QFormLayout(self)
        form.addRow(
            plain_label(t("Type")), _with_help(self.type_combo, "library.limit.type", language)
        )
        form.addRow(plain_label(t("Trigger words")), triggers)
        form.addRow(
            plain_label(t("Your tags")),
            _with_help(self.tags_edit, "library.limit.tags-note", language),
        )
        form.addRow(plain_label(t("Note")), self.note_edit)
        form.addRow(buttons)
        self.show_for(None, None, None)

    def show_for(self, run: Run | None, facts: FileFacts | None, record: FileRecord | None) -> None:
        """Show the saved data of `run`, with `facts` the selected file and `record` its own.
        What the user typed and did not save stays when it is for the same place (the page
        read the Library again, or the epoch changed while the form is for the training)."""
        keep = self.is_dirty() and self._same_place(run, facts)
        self._run, self._facts, self._record = run, facts, record
        self.setEnabled(run is not None and facts is not None)
        if not keep or run is None:
            self._load_saved()
            return
        self._saved = form_for(run, record, only_this_file=self.only_file_check.isChecked())
        if self.proposed_check.isChecked():
            self._proposed_toggled(True)  # the proposed words of the file now selected
        self._placeholders(self.only_file_check.isChecked())
        self._update_state()

    def would_drop_edits(self, run: Run | None, facts: FileFacts | None) -> bool:
        """Whether showing `run` and `facts` would drop what the user typed and did not save."""
        return self.is_dirty() and not self._same_place(run, facts)

    def _same_place(self, run: Run | None, facts: FileFacts | None) -> bool:
        if run is None or self._run is None:
            return False
        if (run.folder, run.name) != (self._run.folder, self._run.name):
            return False
        if not self.only_file_check.isChecked():
            return True
        return facts is not None and self._facts is not None and facts.path == self._facts.path

    def _only_file_toggled(self, on: bool) -> None:
        if self.current_form() != self._saved and not self._confirm(
            t("Your changes are not saved. Drop them?")
        ):
            self.only_file_check.blockSignals(True)
            self.only_file_check.setChecked(not on)
            self.only_file_check.blockSignals(False)
            return
        self._load_saved()

    def current_form(self) -> UserForm:
        kind = self.type_combo.currentData()
        proposed = self.proposed_check.isChecked()
        return UserForm(
            type=kind if kind in LORA_TYPES else None,
            # the field then only shows the proposed words: they are not the user's
            triggers="" if proposed else self.triggers_edit.text(),
            use_proposed=proposed,
            tags=self.tags_edit.text(),
            note=self.note_edit.toPlainText(),
        )

    def is_dirty(self) -> bool:
        return self.isEnabled() and self.current_form() != self._saved

    def set_saving(self, saving: bool) -> None:
        self.save_button.setEnabled(not saving and self.is_dirty())
        if saving:
            self.state_label.setText(t("Saving..."))
            self.state_label.setStyleSheet("")

    def _load_saved(self) -> None:
        only_file = self.only_file_check.isChecked()
        if self._run is None:
            self._saved = UserForm()
        else:
            self._saved = form_for(self._run, self._record, only_this_file=only_file)
        saved = self._saved
        self.type_combo.setCurrentIndex(max(0, self.type_combo.findData(saved.type)))
        self.triggers_edit.setText(saved.triggers)
        self.proposed_check.setChecked(saved.use_proposed)
        self.tags_edit.setText(saved.tags)
        self.note_edit.setPlainText(saved.note)
        self._proposed_toggled(saved.use_proposed)
        self._placeholders(only_file)
        self._update_state()

    def _placeholders(self, only_file: bool) -> None:
        run_form = None if self._run is None else form_for(self._run, None, only_this_file=False)
        if only_file and run_form is not None:
            self.tags_edit.setPlaceholderText(run_form.tags)
            self.note_edit.setPlaceholderText(run_form.note)
        else:
            self.tags_edit.setPlaceholderText("")
            self.note_edit.setPlaceholderText("")

    def _proposed_toggled(self, on: bool) -> None:
        self.triggers_edit.setReadOnly(on)
        proposed = "" if self._facts is None else proposed_text(self._facts)
        if on:
            self.triggers_edit.setText(proposed)
        self.triggers_edit.setPlaceholderText(proposed or t("no trigger word"))
        self._update_state()

    def _update_state(self) -> None:
        dirty = self.is_dirty()
        self.save_button.setEnabled(dirty)
        self.revert_button.setEnabled(dirty)
        self.state_label.setText(t("Not saved") if dirty else "")
        self.state_label.setStyleSheet(WARNING_STYLE if dirty else "")

    def _save(self) -> None:
        self.save_requested.emit(self.current_form(), self.only_file_check.isChecked())
