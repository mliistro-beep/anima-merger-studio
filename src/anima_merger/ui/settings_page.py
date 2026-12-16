"""The Settings page: what `runtime/` keeps in the settings file, shown and edited.

The reading, checking and saving are those of `runtime/settings.py` and `runtime/settings_edit.py`;
this page only passes what the user typed and shows the answer in plain words. A settings file
that cannot be read is explained and left alone: the form is disabled until the file is fixed
(by hand) and reloaded, and the app never replaces it with defaults.
"""

import os
import sys
from collections.abc import Callable, Mapping
from pathlib import Path

from PySide6.QtCore import QLocale, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLayout,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import N_, current_language, t
from anima_merger.runtime.language import effective_language
from anima_merger.runtime.model_check import ModelState
from anima_merger.runtime.settings import MAX_GPU_INDEX, Settings, load_settings
from anima_merger.runtime.settings_edit import (
    ImagesFolderRefused,
    SavedEdits,
    describe_data_dir,
    linked_model_rows,
    save_edits,
    save_images_dir,
    settings_warnings,
)
from anima_merger.ui.widgets.civitai_images import CivitaiImagesBox
from anima_merger.ui.widgets.civitai_sites import CivitaiSitesBox
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.images_folder import ImagesFolderBox
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.library_folders import LibraryFoldersBox
from anima_merger.ui.widgets.output_folders import OutputFoldersBox
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.ui.widgets.recent_files import RecentFilesBox

_AUTOMATIC = N_("Automatic")
_LANGUAGE_NAMES = {"it": "Italiano", "en": "English"}
_STATE_WORDS = {
    ModelState.READY: N_("Ready"),
    ModelState.RECHECK: N_("Check again"),
    ModelState.FILE_GONE: N_("File not found"),
    ModelState.MISSING: N_("Not linked"),
}
_ERROR_STYLE = "color: #b00020;"
_DATA_DIR_NOTE = N_(
    "The data folder takes effect the next time the app starts: the app then installs what it "
    "needs there, which takes several GB and some time."
)
_LANGUAGE_NOTE = N_(
    "The new language applies the next time the app starts. Until then the window stays as it is."
)
_TIPS = {
    "data": N_(
        "Where the app keeps its Python environment, models and generated files. It can take "
        "more than 10 GB, so choose a disk with room. A change takes effect the next time the "
        "app starts."
    ),
    "images": N_(
        "Where the generated preview images are saved. Leave it empty to use the folder "
        "Anima Merger Studio among your pictures. The line below says which folder is in use. "
        "A folder chosen with Browse, or written and confirmed with Enter, is saved at once; "
        "otherwise press Save."
    ),
    "gpu": N_(
        "Which graphics card makes the previews, when the computer has more than one "
        "(0 is the first). Automatic uses the first. Merging and analysis do not use it."
    ),
    "language": N_(
        "The language of the window and of the explanations next to each option. Automatic "
        "follows the language of the system. A change applies the next time the app starts."
    ),
}


def _images_note(saved: SavedEdits) -> tuple[str, ...]:
    folder = saved.settings.images_dir
    if folder is None or os.path.isdir(folder):
        return ()
    return (t("The images folder is not there yet: it is made with the first image."),)


class SettingsPage(QWidget):
    settings_saved = Signal(object)  # the Settings that were written

    def __init__(
        self,
        settings_path: Path,
        *,
        locale_name: Callable[[], str] = lambda: QLocale().name(),
        environment: Mapping[str, str] | None = None,
        open_runtime: Callable[[], object] | None = None,
        language: Callable[[], str] = current_language,
        choose_folder: Callable[[], str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.settings_path = settings_path
        self._open_runtime = open_runtime
        self._locale_name = locale_name
        self._environment = os.environ if environment is None else environment
        self.library_box = LibraryFoldersBox(settings_path, language, choose_folder=choose_folder)
        self.library_box.folders_saved.connect(self._box_saved)
        self.civitai_box = CivitaiSitesBox(settings_path, language)
        self.civitai_box.sites_saved.connect(self._box_saved)
        self.civitai_images_box = CivitaiImagesBox(settings_path, language)
        self.civitai_images_box.images_saved.connect(self._box_saved)
        self.output_box = OutputFoldersBox(settings_path, language)
        self.output_box.folders_saved.connect(self._box_saved)
        self.recent_box = RecentFilesBox(settings_path, language)
        self.settings = Settings()
        self._language = language
        self._build()
        self.reload()

    def reload(self) -> None:
        """Read the file again and show it; a file that cannot be read disables the form."""
        try:
            settings = load_settings(self.settings_path)
        except AnimaMergerError as exc:
            self._set_form_enabled(False)
            self._show_error(str(exc))
            return
        self.settings = settings
        self._show_settings(settings)
        self._set_form_enabled(True)
        self.message_label.clear()
        self.message_label.setStyleSheet("")
        self._show_warnings(())

    def _reload_clicked(self) -> None:
        self.output_box.drop_refused()
        self.reload()

    def _build(self) -> None:
        self.data_dir_picker = PathPicker(t("Data folder"), "folder", t("Default folder"))
        self.images_dir_picker = PathPicker(t("Images folder"), "folder", t("Default folder"))
        self.images_box = ImagesFolderBox(current_language)
        self.images_dir_picker.edit.textChanged.connect(
            lambda _text: self.images_box.set_typed(self.images_dir_picker.path())
        )
        # A folder chosen on purpose (Browse, Enter) is saved at once, and alone.
        self.images_dir_picker.browsed.connect(lambda _path: self._save_images_dir())
        self.images_dir_picker.edit.returnPressed.connect(self._save_images_dir)
        self.data_dir_note = plain_label(wrap=True)
        self.gpu_spin = QSpinBox()
        self.gpu_spin.setRange(-1, MAX_GPU_INDEX)
        self.gpu_spin.setSpecialValueText(t(_AUTOMATIC))
        self.gpu_spin.setAccessibleName(t("Graphics card"))
        self.language_combo = QComboBox()
        self.language_combo.setAccessibleName(t("Language"))
        self.message_label = plain_label(wrap=True)
        self.warning_label = plain_label(wrap=True)
        self.save_button = QPushButton(t("Save"))
        self.reload_button = QPushButton(t("Reload"))
        self.reload_button.setToolTip(
            t("Read the settings file again and drop what you changed here and did not save.")
        )
        self.save_button.clicked.connect(self._save)
        self.reload_button.clicked.connect(self._reload_clicked)
        self.data_dir_picker.setToolTip(t(_TIPS["data"]))
        self.images_dir_picker.setToolTip(t(_TIPS["images"]))
        self.gpu_spin.setToolTip(t(_TIPS["gpu"]))
        self.language_combo.setToolTip(t(_TIPS["language"]))
        self.models_table = self._build_models_table()
        self._assemble_tabs(self._general_form(), self._models_title())
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.tabs, 1)
        # Below the tabs: what saving or reading the file said is seen from every tab.
        outer.addWidget(self.message_label)
        outer.addWidget(self.warning_label)

    def _general_form(self) -> QVBoxLayout:
        """The fields of the General tab, with Save and Reload under them."""
        form = QFormLayout()
        form.addRow(
            plain_label(t("Data folder")), self._with_help(self.data_dir_picker, "setup.data-dir")
        )
        form.addRow("", self.data_dir_note)
        form.addRow(plain_label(t("Images folder")), self.images_dir_picker)
        form.addRow("", self.images_box)
        form.addRow(
            plain_label(t("Graphics card")),
            self._with_help(self.gpu_spin, "app.limit.graphics-card", stretch=True),
        )
        form.addRow(
            plain_label(t("Language")),
            self._with_help(self.language_combo, "app.limit.language", stretch=True),
        )
        buttons = QHBoxLayout()
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.reload_button)
        buttons.addWidget(HelpButton("app.limit.settings-file", self._language))
        buttons.addStretch(1)
        general = QVBoxLayout()
        general.addLayout(form)
        general.addLayout(buttons)
        return general

    def _models_title(self) -> QHBoxLayout:
        """The title of the Preview models tab, with the Runtime and models button."""
        self.runtime_button = QPushButton(t("Runtime and models..."))
        self.runtime_button.setToolTip(
            t(
                "Open the window that shows the runtime and links the models of the previews: "
                "choose a copy you have (its SHA-256 is checked), verify, unlink or download."
            )
        )
        self.runtime_button.clicked.connect(self._runtime_clicked)
        self.runtime_button.setEnabled(self._open_runtime is not None)
        models_title = QHBoxLayout()
        models_title.addWidget(
            plain_label(
                t("Linked models (the previews need them; read only here)"), bold=True, wrap=True
            ),
            1,
        )
        models_title.addWidget(HelpButton("models.limit.states", self._language))
        models_title.addWidget(self.runtime_button)
        return models_title

    def _assemble_tabs(self, general: QVBoxLayout, models_title: QHBoxLayout) -> None:
        self.tabs = QTabWidget()
        self._tab_keys: list[str] = []
        self._add_tab("general", t("General"), general)
        self._add_tab(
            "models",
            t("Preview models"),
            models_title,
            self.models_table,
            expanding=self.models_table,
        )
        self._add_tab("folders", t("Folders and recent files"), self.output_box, self.recent_box)
        self._add_tab(
            "library",
            t("Library and Civitai"),
            self.library_box,
            self.civitai_box,
            self.civitai_images_box,
        )

    def _add_tab(
        self, key: str, title: str, *parts: QWidget | QLayout, expanding: QWidget | None = None
    ) -> None:
        """A tab with these parts from the top, in a scroll area: a small window still reaches
        all of them (decision of M4.8d2). The `expanding` part takes the free height; without
        one the parts stay at the top."""
        content = QWidget()
        layout = QVBoxLayout(content)
        for part in parts:
            if isinstance(part, QLayout):
                layout.addLayout(part)
            else:
                layout.addWidget(part, 1 if part is expanding else 0)
        if expanding is None:
            layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(content)
        self.tabs.addTab(scroll, title)
        self._tab_keys.append(key)

    def show_tab(self, key: str) -> None:
        """Show the tab with this key: general, models, folders or library; another key leaves
        the tab shown."""
        if key in self._tab_keys:
            self.tabs.setCurrentIndex(self._tab_keys.index(key))

    def _with_help(self, field: QWidget, key: str, *, stretch: bool = False) -> QHBoxLayout:
        """The field with the ? of its card beside it (a short field keeps its own width)."""
        row = QHBoxLayout()
        row.addWidget(field, 0 if stretch else 1)
        row.addWidget(HelpButton(key, self._language))
        if stretch:
            row.addStretch(1)
        return row

    def _build_models_table(self) -> QTableWidget:
        table = QTableWidget(0, 4)
        table.setHorizontalHeaderLabels([t("Model"), t("State"), t("File"), t("What to do")])
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        return table

    def _set_form_enabled(self, enabled: bool) -> None:
        for widget in (
            self.data_dir_picker,
            self.images_dir_picker,
            self.gpu_spin,
            self.language_combo,
            self.save_button,
        ):
            widget.setEnabled(enabled)
        self.output_box.set_enabled(enabled)
        self.library_box.set_enabled(enabled)
        self.civitai_box.set_enabled(enabled)
        self.civitai_images_box.set_enabled(enabled)

    def _show_settings(self, settings: Settings) -> None:
        self.images_box.set_saved(settings.images_dir)
        self.data_dir_picker.set_path("" if settings.data_dir is None else str(settings.data_dir))
        self.images_dir_picker.set_path(
            "" if settings.images_dir is None else str(settings.images_dir)
        )
        self.gpu_spin.setValue(
            self.gpu_spin.minimum() if settings.gpu_index is None else settings.gpu_index
        )
        if self.images_box.isVisible():  # else it reads the folder when it is shown
            self.images_box.refresh()
        self._fill_languages(settings)
        self.data_dir_note.setText(
            describe_data_dir(settings, sys.platform, self._environment, Path.home())
        )
        self._fill_models(settings)
        self.output_box.show_settings(settings)
        self.library_box.show_folders(settings.library_dirs)
        self.civitai_box.show_choice(settings.civitai_sites)
        self.civitai_images_box.show_settings(settings)

    def _box_saved(self, settings: Settings) -> None:
        """A folder of the Library or of the new models, or the Civitai choice, changed: the file
        has it already."""
        self.settings = settings
        self.settings_saved.emit(settings)

    def _fill_languages(self, settings: Settings) -> None:
        system = effective_language(Settings(), self._locale_name())
        self.language_combo.clear()
        self.language_combo.addItem(
            t("Automatic (now: {language})", language=_LANGUAGE_NAMES[system]), None
        )
        for code, name in _LANGUAGE_NAMES.items():
            self.language_combo.addItem(name, code)
        self.language_combo.setCurrentIndex(
            self.language_combo.findData(settings.explanation_language)
        )

    def _runtime_clicked(self) -> None:
        if self._open_runtime is not None:
            self._open_runtime()

    def refresh_models(self) -> None:
        """Show the links as the file has them now (after a job of the Runtime and models
        window); the other fields keep what the user typed and did not save."""
        try:
            settings = load_settings(self.settings_path)
        except AnimaMergerError as exc:
            self._show_error(str(exc))
            return
        self._fill_models(settings)

    def _fill_models(self, settings: Settings) -> None:
        rows = linked_model_rows(settings)
        self.models_table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            texts = (
                row.label,
                t(_STATE_WORDS[row.state]),
                "" if row.path is None else str(row.path),
                row.advice,
            )
            for column, text in enumerate(texts):
                self.models_table.setItem(index, column, QTableWidgetItem(text))
        self.models_table.resizeColumnsToContents()

    def _save(self) -> None:
        """Apply the form to the file as it is now (not as it was shown), see `save_edits`."""
        gpu = self.gpu_spin.value()
        try:
            saved = save_edits(
                self.settings_path,
                data_dir=self.data_dir_picker.path(),
                images_dir=self.images_dir_picker.path(),
                gpu_index=None if gpu == self.gpu_spin.minimum() else gpu,
                explanation_language=self.language_combo.currentData(),
            )
        except AnimaMergerError as exc:
            self._save_failed(exc)
            return
        self.reload()
        self.message_label.setText(self._saved_text(saved))
        self._show_warnings(saved.warnings)
        self.settings_saved.emit(saved.settings)

    def _save_failed(self, problem: AnimaMergerError) -> None:
        if isinstance(problem, ImagesFolderRefused):
            self.images_box.set_refused()
        self._show_error(str(problem))

    def _save_images_dir(self) -> None:
        """Save the images folder alone: the other fields keep what was typed and not saved."""
        try:
            saved = save_images_dir(self.settings_path, self.images_dir_picker.path())
        except AnimaMergerError as exc:
            self._save_failed(exc)
            return
        self.settings = saved.settings
        folder = saved.settings.images_dir
        self.images_box.set_saved(folder)
        self.images_dir_picker.set_path("" if folder is None else str(folder))
        self.images_box.refresh()
        self.message_label.setStyleSheet("")
        self.message_label.setText(" ".join((t("Images folder saved."), *_images_note(saved))))
        self.settings_saved.emit(saved.settings)

    def _saved_text(self, saved: SavedEdits) -> str:
        """`Saved.` and, in whole sentences, what only applies at the next start of the app."""
        sentences = [t("Saved."), *_images_note(saved)]
        if saved.data_dir_changed:
            sentences.append(t(_DATA_DIR_NOTE))
        if effective_language(saved.settings, self._locale_name()) != current_language():
            sentences.append(t(_LANGUAGE_NOTE))
        return " ".join(sentences)

    def _show_warnings(self, extra: tuple[str, ...]) -> None:
        """What the user should know but which does not stop anything: the folder of the
        settings file may be written by others, and the warnings about a new data folder."""
        self.warning_label.setText("\n".join((*settings_warnings(self.settings_path), *extra)))

    def _show_error(self, text: str) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(_ERROR_STYLE)
