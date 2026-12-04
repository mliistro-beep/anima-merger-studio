"""Civitai in the Settings page: whether the Library may ask it, and which sites.

Off until the user checks the box; then "both" is proposed (civitai.com first, then civitai.red,
which shows models civitai.com may hide). A change is saved at once
(`viewmodel.library_civitai.set_civitai_sites`) and said with `sites_saved`, so the Library page
reads it again. Nothing is sent from here.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QVBoxLayout, QWidget

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t
from anima_merger.runtime.settings import CivitaiChoice
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.library_civitai import set_civitai_sites

_PROPOSED: CivitaiChoice = "both"
_SITES: tuple[CivitaiChoice, ...] = ("both", "com", "red")


class CivitaiSitesBox(QWidget):
    sites_saved = Signal(object)  # the Settings written

    def __init__(
        self,
        settings_path: Path,
        language: Callable[[], str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings_path = settings_path
        self._saved: CivitaiChoice = "off"  # what the file has: shown again when a save fails
        self.on_box = QCheckBox(t("Look up the LoRAs of the Library on Civitai"))
        self.on_box.setToolTip(
            t(
                "Only when you ask, from the Civitai tab of the Library: the SHA-256 of the file "
                "is sent to the sites chosen here, nothing else. Off: nothing is ever sent."
            )
        )
        self.site_combo = QComboBox()
        self.site_combo.setAccessibleName(t("Civitai sites"))
        self.site_combo.addItem(t("civitai.com, then civitai.red"), "both")
        self.site_combo.addItem(t("civitai.com only"), "com")
        self.site_combo.addItem(t("civitai.red only"), "red")
        self.site_combo.setToolTip(
            t(
                "civitai.red shows models that civitai.com may hide, not only adult ones. The "
                "first choice asks civitai.com, then civitai.red for the files civitai.com does "
                "not have."
            )
        )
        self.message_label = plain_label(wrap=True)
        self.message_label.hide()
        self.on_box.toggled.connect(self._changed)
        self.site_combo.activated.connect(self._changed)
        row = QHBoxLayout()
        row.addWidget(self.on_box)
        row.addWidget(self.site_combo, 1)
        row.addWidget(HelpButton("library.limit.civitai", language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addWidget(self.message_label)

    def choice(self) -> CivitaiChoice:
        if not self.on_box.isChecked():
            return "off"
        return _SITES[max(0, self.site_combo.currentIndex())]

    def show_choice(self, choice: CivitaiChoice) -> None:
        self._saved = choice
        self.on_box.blockSignals(True)
        self.on_box.setChecked(choice != "off")
        self.on_box.blockSignals(False)
        self.site_combo.setCurrentIndex(_SITES.index(_PROPOSED if choice == "off" else choice))
        self.site_combo.setEnabled(self.on_box.isEnabled() and choice != "off")

    def set_enabled(self, enabled: bool) -> None:
        self.on_box.setEnabled(enabled)
        self.site_combo.setEnabled(enabled and self.on_box.isChecked())

    def _changed(self) -> None:
        choice = self.choice()
        try:
            settings = set_civitai_sites(self._settings_path, choice)
        except AnimaMergerError as exc:
            self.show_choice(self._saved)  # the file still has it
            self._say(str(exc), error=True)
            return
        self.show_choice(settings.civitai_sites)
        self._say(t("Civitai is off.") if choice == "off" else t("Civitai choice saved."))
        self.sites_saved.emit(settings)

    def _say(self, text: str, *, error: bool = False) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if error else "")
        self.message_label.setVisible(bool(text))
