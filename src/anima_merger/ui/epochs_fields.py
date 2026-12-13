"""The input fields of the epochs mode of the Compatibility page: where the epochs are, the
options given once for every epoch, and the base checkpoint.

The epochs are one folder (the files of one training) or some files, chosen with two buttons:
only the field of the choice is shown, the other keeps its value. The list of files has Add
files... and Remove only: the files say their own order. The strength is always shown; the block
weights (an editor in a window, for the generation the epochs are measured on) and the generation
the LoRA was made for are advanced. Every change looks at the epochs again off the window's
thread (`viewmodel.epochs_form.look_at_epochs`: headers only), and a line says what was found.
The fields make an `EpochsForm`; what to do with it is in `compat_page`.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.arch import GENERATIONS
from anima_merger.i18n import N_, t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.widgets.choice_combo import ChoiceCombo
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.lora_list import WeightsDialog
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.analysis_failure import failure_text
from anima_merger.viewmodel.bake_form import weights_is_default
from anima_merger.viewmodel.epochs_form import (
    MAX_FILES,
    EpochsForm,
    EpochsLook,
    EpochsSource,
    hidden_note,
    look_at_epochs,
    look_text,
)
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.path_text import expand_home

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_ALL_BLOCKS = N_("every block fully")
_FILE_FILTER = N_("Safetensors models (*.safetensors)")
_NO_LAYOUT = N_(
    "Choose the epochs first: the block weights are written for the generation they are "
    "measured on."
)
type LookKey = tuple[EpochsSource, str, tuple[str, ...], str]


def _key(form: EpochsForm) -> LookKey:
    """What a look depends on: the place of the epochs and the generation."""
    return (form.source, form.folder, form.files, form.source_blocks)


class EpochsFields(OperationFields):
    PAGE_KEY = "compatibility-epochs"

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True
        self._rows: dict[str, list[QWidget]] = {}
        self._files: tuple[str, ...] = ()
        self._weights = ""
        self._look: EpochsLook | None = None
        self._look_key: LookKey | None = None
        self._pending_key: LookKey | None = None
        self.weights_dialog: WeightsDialog | None = None
        self._look_call = BackgroundCall(self)
        self._look_call.done.connect(self._on_looked)
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._build_place()
        self._build_options()
        self.base = ModelPicker(
            t("Base checkpoint (optional)"), "checkpoint", settings_path=self._context.settings_path
        )
        self.base.picker.edit.textChanged.connect(self._on_change)
        self.base.facts_changed.connect(self._on_change)
        self._row("base", t("Base checkpoint"), self.base, "compat.base", advanced=False)
        self.hidden_note = self._note("hidden-note")
        self._loading = False
        context.modes.mode_changed.connect(lambda _mode: self._refresh())
        self._refresh()
        self._look_again()

    # -- reading ------------------------------------------------------------------------------

    def source(self) -> EpochsSource:
        return EpochsSource.FILES if self.files_button.isChecked() else EpochsSource.FOLDER

    def current_form(self) -> EpochsForm:
        return EpochsForm(
            source=self.source(),
            folder=self.folder.path(),
            files=self._files,
            strength=self.strength_edit.text(),
            weights=self._weights,
            source_blocks=self.source_combo.value(),
            base=self.base.path(),
        )

    def look(self) -> EpochsLook | None:
        """What the headers of the epochs in the fields say, or None while they are read."""
        if self._look_key != _key(self.current_form()):
            return None
        return self._look

    def is_reading(self) -> bool:
        """Whether the epochs or the base are still being read."""
        return self._look_call.is_running() or self.base.is_reading()

    def pickers(self) -> list[ModelPicker]:
        return [self.base]

    # -- building -----------------------------------------------------------------------------

    def _build_place(self) -> None:
        self.folder_button = QRadioButton(t("One folder"))
        self.files_button = QRadioButton(t("Some files"))
        self.folder_button.setChecked(True)
        self._place_group = QButtonGroup(self)
        for button in (self.folder_button, self.files_button):
            self._place_group.addButton(button)
        self.folder_button.toggled.connect(self._on_change)
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.folder_button)
        row.addWidget(self.files_button)
        row.addStretch(1)
        self._row("source", t("The epochs"), box, "compat.limit.epochs-files", advanced=False)
        self.folder = PathPicker(
            t("Folder of the epochs"), "folder", t("The folder of one training (up to 200 files)")
        )
        self.folder.edit.textChanged.connect(self._on_change)
        self._row("folder", t("Folder"), self.folder, "compat.epochs", advanced=False)
        self._build_file_list()
        self.look_label = self._note("look")

    def _build_file_list(self) -> None:
        self.file_list = QListWidget()
        self.file_list.setAccessibleName(t("Epoch files"))
        self.file_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.file_list.setMaximumHeight(160)
        self.file_list.itemSelectionChanged.connect(self._refresh)
        self.add_button = QPushButton(t("Add files..."))
        self.add_button.clicked.connect(self._choose_files)
        self.remove_button = QPushButton(t("Remove"))
        self.remove_button.setToolTip(t("Remove the selected files from the list."))
        self.remove_button.clicked.connect(self._remove_selected)
        self.count_label = plain_label()
        buttons = QHBoxLayout()
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self.add_button)
        buttons.addWidget(self.remove_button)
        buttons.addWidget(self.count_label, 1)
        host = QWidget()
        column = QVBoxLayout(host)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.file_list)
        column.addLayout(buttons)
        self._row("files", t("Files"), host, "compat.epochs", advanced=False)

    def _build_options(self) -> None:
        self.strength_edit = QLineEdit()
        self.strength_edit.setPlaceholderText("1")
        self.strength_edit.setAccessibleName(t("Strength of every epoch"))
        self.strength_edit.textChanged.connect(self._on_change)
        self._row(
            "strength",
            t("Strength"),
            self.strength_edit,
            "compat.limit.epochs-options",
            advanced=False,
        )
        self.weights_button = QPushButton(t("Weights..."))
        self.weights_button.clicked.connect(self._open_weights)
        self.weights_label = plain_label(t(_ALL_BLOCKS))
        weights = QWidget()
        box = QHBoxLayout(weights)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.weights_button)
        box.addWidget(self.weights_label, 1)
        self._row("weights", t("Block weights"), weights, "compat.weights", advanced=True)
        blocks = [(str(count), t("{blocks} blocks", blocks=count)) for count in GENERATIONS]
        self.source_combo = ChoiceCombo(
            [("", t("Automatic")), *blocks], t("Generation the LoRA was made for")
        )
        self.source_combo.currentIndexChanged.connect(self._on_change)
        self._row(
            "source-blocks",
            t("Made for"),
            self.source_combo,
            "compat.source-blocks",
            advanced=True,
        )

    # -- the files ------------------------------------------------------------------------------

    def set_files(self, files: tuple[str, ...]) -> None:
        """Show these files in the list (empty texts and repeated files are left out)."""
        seen: list[str] = []
        for text in files:
            path = expand_home(text).strip()
            if path and path not in seen:
                seen.append(path)
        self._files = tuple(seen)
        self.file_list.clear()
        self.file_list.addItems(list(self._files))
        self._on_change()

    def _choose_files(self) -> None:
        chosen, _ = QFileDialog.getOpenFileNames(self, t("Epoch files"), "", t(_FILE_FILTER))
        if chosen:
            self.set_files((*self._files, *chosen))

    def _remove_selected(self) -> None:
        rows = {self.file_list.row(item) for item in self.file_list.selectedItems()}
        self.set_files(tuple(path for row, path in enumerate(self._files) if row not in rows))

    # -- the weights ----------------------------------------------------------------------------

    def set_weights(self, text: str) -> None:
        self._weights = "" if weights_is_default(text) else text.strip()
        self.weights_label.setText(t(_ALL_BLOCKS) if not self._weights else self._weights)
        self._on_change()

    def _open_weights(self) -> None:
        look = self.look()
        if look is None or look.target_blocks is None:
            return
        dialog = WeightsDialog(
            look.target_blocks,
            self._weights,
            self.window(),
            settings_path=self._context.settings_path,
        )
        dialog.accepted.connect(lambda: self.set_weights(dialog.editor.text()))
        dialog.finished.connect(lambda _result: self._forget_dialog(dialog))
        self.weights_dialog = dialog
        dialog.open()

    def _forget_dialog(self, dialog: WeightsDialog) -> None:
        if self.weights_dialog is dialog:
            self.weights_dialog = None
        dialog.deleteLater()

    # -- reacting -----------------------------------------------------------------------------

    def look_again_if_refused(self) -> None:
        """Read the epochs again when the last look found a problem: the folder or the files
        may have been fixed on disk since (a look that found the epochs is kept)."""
        if self._look is not None and self._look.problem and not self._look_call.is_running():
            self._look, self._look_key = None, None
            self._look_again()
            self._refresh()
            self.changed.emit()

    def _look_again(self) -> None:
        form = self.current_form()
        key = _key(form)
        if key == self._look_key and self._look is not None:
            return
        self._look, self._look_key = None, None
        self._pending_key = key
        self._look_call.start(lambda: (key, look_at_epochs(form)))

    def _on_looked(self, outcome: object) -> None:
        if isinstance(outcome, tuple):
            self._look_key, self._look = outcome
        else:  # an error the look did not expect: say it in plain words, for the key it read
            self._look_key = self._pending_key
            self._look = EpochsLook(problem=failure_text(outcome, "analysis"))
        self._refresh()
        self.changed.emit()

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._look_again()
        self._refresh()
        self.changed.emit()

    def _refresh(self) -> None:
        files = self.source() is EpochsSource.FILES
        for widget in self._rows["folder"]:
            self._context.modes.set_wanted(widget, not files)
        for widget in self._rows["files"]:
            self._context.modes.set_wanted(widget, files)
        self.count_label.setText(
            t("{count} of {maximum} files", count=len(self._files), maximum=MAX_FILES)
        )
        self.remove_button.setEnabled(bool(self.file_list.selectedItems()))
        look = self.look()
        known = look is not None and look.target_blocks is not None and not look.problem
        self.weights_button.setEnabled(known)
        self.weights_button.setToolTip("" if known else t(_NO_LAYOUT))
        self._show_note(self.look_label, look_text(look))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(self.current_form()) if simple else "")
