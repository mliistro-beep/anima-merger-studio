"""The images of Civitai in the Settings page (M5r6b): whether a search downloads them, and up to
which level.

On at first, up to PG-13. R, X and XXX stay greyed out until the user ticks "Show the adult
levels" and confirms a warning (adult content, adults only); unticking it brings a higher limit
back to PG-13. Each change is saved at once (`viewmodel.library_civitai_images`); a lower limit
then deletes the images above it, off the window's thread. Nothing is downloaded from here: only
a search does.
"""

from collections.abc import Callable
from pathlib import Path
from typing import cast

from PySide6.QtCore import Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QVBoxLayout, QWidget

from anima_merger.core.errors import AnimaMergerError
from anima_merger.i18n import t, tn
from anima_merger.library.civitai_images_fetch import PruneOutcome
from anima_merger.runtime.settings import (
    ADULT_LIMITS,
    IMAGE_LIMITS,
    ImageLimit,
    Settings,
)
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.message_box import ask_yes_no
from anima_merger.ui.widgets.styles import ERROR_STYLE
from anima_merger.viewmodel.library_civitai_images import (
    prune_civitai_images,
    save_civitai_images,
)

Confirm = Callable[[str], bool]


def adult_warning() -> str:
    return t(
        "R, X and XXX images show adult content (nudity, sex). Unlock them only if you are an "
        "adult (18 or older, or the age of your country) and the people who use this computer "
        "are too. The level is the one Civitai gives each image and may be wrong. Unlock the "
        "adult levels?"
    )


class CivitaiImagesBox(QWidget):
    images_saved = Signal(object)  # the Settings written

    def __init__(
        self,
        settings_path: Path,
        language: Callable[[], str],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._settings_path = settings_path
        self._saved = Settings()  # what the file has: shown again when a save fails
        self.confirm: Confirm = self._ask
        self._pruning = BackgroundCall(self)
        self._pruning.done.connect(self._pruned)
        self.on_box = QCheckBox(t("Download up to 4 images of Civitai for each LoRA found"))
        self.on_box.setToolTip(
            t(
                "Only during a search on Civitai, into the data folder of the app, never beside "
                "your models. Off: a search downloads no image."
            )
        )
        self.limit_combo = QComboBox()
        self.limit_combo.setAccessibleName(t("Highest level of the images"))
        for limit in IMAGE_LIMITS:
            self.limit_combo.addItem(t("Up to {limit}", limit=limit), limit)
        self.adult_box = QCheckBox(t("Show the adult levels (R, X, XXX)"))
        self.message_label = plain_label(wrap=True)
        self.message_label.hide()
        self.on_box.toggled.connect(lambda on: self._save(on=on))
        self.limit_combo.activated.connect(lambda _: self._save(limit=self.limit()))
        self.adult_box.toggled.connect(self._adult_toggled)
        self._lay_out(language)

    def _lay_out(self, language: Callable[[], str]) -> None:
        row = QHBoxLayout()
        row.addWidget(self.on_box)
        row.addWidget(self.limit_combo, 1)
        row.addWidget(HelpButton("library.limit.civitai-images", language))
        adult = QHBoxLayout()
        adult.addWidget(self.adult_box)
        adult.addStretch(1)
        adult.addWidget(HelpButton("library.warning.civitai-adult", language))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(row)
        layout.addLayout(adult)
        layout.addWidget(self.message_label)

    def limit(self) -> ImageLimit:
        return IMAGE_LIMITS[max(0, self.limit_combo.currentIndex())]

    def is_limit_enabled(self, limit: ImageLimit) -> bool:
        model = cast(QStandardItemModel, self.limit_combo.model())
        return model.item(IMAGE_LIMITS.index(limit)).isEnabled()

    def choose_limit(self, limit: ImageLimit) -> None:
        """Choose `limit` as the user would (it must be enabled)."""
        index = IMAGE_LIMITS.index(limit)
        self.limit_combo.setCurrentIndex(index)
        self.limit_combo.activated.emit(index)

    def show_settings(self, settings: Settings) -> None:
        self._saved = settings
        for box, checked in (
            (self.on_box, settings.civitai_images),
            (self.adult_box, settings.civitai_adult),
        ):
            box.blockSignals(True)
            box.setChecked(checked)
            box.blockSignals(False)
        model = cast(QStandardItemModel, self.limit_combo.model())
        for index, limit in enumerate(IMAGE_LIMITS):
            model.item(index).setEnabled(settings.civitai_adult or limit not in ADULT_LIMITS)
        self.limit_combo.setCurrentIndex(IMAGE_LIMITS.index(settings.civitai_image_limit))
        self._update_enabled()

    def set_enabled(self, enabled: bool) -> None:
        self.on_box.setEnabled(enabled)
        self.adult_box.setEnabled(enabled)
        self._update_enabled()

    def _update_enabled(self) -> None:
        self.limit_combo.setEnabled(self.on_box.isEnabled() and self.on_box.isChecked())

    def _adult_toggled(self, checked: bool) -> None:
        if checked and not self.confirm(adult_warning()):
            self.show_settings(self._saved)  # left locked
            return
        self._save(adult=checked)

    def _save(
        self, *, on: bool | None = None, limit: ImageLimit | None = None, adult: bool | None = None
    ) -> None:
        try:
            choice = save_civitai_images(self._settings_path, on=on, limit=limit, adult=adult)
        except AnimaMergerError as exc:
            self.show_settings(self._saved)  # the file still has it
            self._say(str(exc), error=True)
            return
        self.show_settings(choice.settings)
        if choice.lowered:
            self._say(t("Civitai images choice saved. Deleting the images above the limit..."))
            settings = choice.settings
            self._pruning.start(lambda: prune_civitai_images(settings))
        else:
            self._say(t("Civitai images choice saved."))
        self.images_saved.emit(choice.settings)

    def _pruned(self, result: object) -> None:
        if isinstance(result, PruneOutcome):
            self._say(_pruned_text(result))
        elif isinstance(result, Exception):  # a damaged index, a folder that cannot be read
            self._say(
                t(
                    "Civitai images choice saved, but the images above the limit could not be "
                    "deleted ({reason}); they are not shown, and the next search deletes them.",
                    reason=str(result),
                ),
                error=True,
            )

    def _say(self, text: str, *, error: bool = False) -> None:
        self.message_label.setText(text)
        self.message_label.setStyleSheet(ERROR_STYLE if error else "")
        self.message_label.setVisible(bool(text))

    def _ask(self, text: str) -> bool:
        return ask_yes_no(self, t("Adult content"), text)


def _pruned_text(outcome: PruneOutcome) -> str:
    text = t("Civitai images choice saved.")
    if outcome.removed:
        text += " " + tn("{count} image deleted.", "{count} images deleted.", outcome.removed)
    if outcome.failed:
        text += " " + tn(
            "{count} image could not be deleted: check the permissions of the data folder.",
            "{count} images could not be deleted: check the permissions of the data folder.",
            outcome.failed,
        )
    return text
