"""The presets of the user in the block weights editor: their place in the list of presets, and
the buttons that save and delete one.

The list on disk (`runtime.weight_presets`) is read again whenever the editor is shown and after
each change, so two editors stay in step. A preset for another block count stays in the list,
turned off, with the reason. What was done, or why it could not be, is said with `said`.
"""

from collections.abc import Callable
from pathlib import Path
from typing import cast

from PySide6.QtCore import Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QInputDialog, QPushButton, QWidget

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.io import short_text
from anima_merger.i18n import t
from anima_merger.runtime.weight_presets import (
    SavedPreset,
    SavedPresets,
    delete_preset,
    load_presets,
    new_preset,
    save_preset,
    weight_presets_path,
)
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label, plain_tooltip
from anima_merger.ui.widgets.message_box import ask_yes_no

HELP_KEY = "anima.limit.saved-presets"


class SavedPresetsBar(QWidget):
    said = Signal(str, bool)  # a sentence for the user, and whether it is an error

    def __init__(
        self,
        combo: QComboBox,
        settings_path: Path,
        weights_now: Callable[[], tuple[int, str] | None],
        language: Callable[[], str],
        parent: QWidget | None = None,
    ) -> None:
        """`combo` already holds the presets of the app; `weights_now` gives the block count and
        the text to save, or None (the reason already shown) when there is nothing to save."""
        super().__init__(parent)
        self._combo = combo
        self._app_presets = combo.count()
        self._path = weight_presets_path(settings_path)
        self._weights_now = weights_now
        self._block_count = 0
        self.ask_name: Callable[[str], str | None] = self._ask_name
        self.confirm: Callable[[str, str], bool] = lambda title, text: ask_yes_no(self, title, text)
        self._last_name = ""  # offered again after a name that was refused
        self.save_button = QPushButton(t("Save as preset..."))
        self.save_button.setToolTip(
            t("Keep these weights under a name, to use them again on a model with as many blocks.")
        )
        self.save_button.clicked.connect(self._save)
        self.delete_button = QPushButton(t("Delete preset..."))
        self.delete_button.clicked.connect(self._delete)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(plain_label(t("Your presets")))
        row.addWidget(self.save_button)
        row.addWidget(self.delete_button)
        row.addWidget(HelpButton(HELP_KEY, language))
        row.addStretch(1)
        combo.currentIndexChanged.connect(lambda _index: self._update_delete())
        self._update_delete()

    def selected(self) -> SavedPreset | None:
        """The preset of the user chosen in the list, or None."""
        data = self._combo.currentData()
        return data if isinstance(data, SavedPreset) else None

    def set_block_count(self, block_count: int) -> None:
        self._block_count = block_count
        self.refresh()

    def refresh(self, select: str = "") -> None:
        """Show the presets as they are on disk now; `select`, or the one chosen before, is
        chosen when it is there and fits the model."""
        before = self.selected()
        wanted = select or ("" if before is None else before.name)
        problem = ""
        try:
            saved = load_presets(self._path)
        except AnimaMergerError as exc:
            saved, problem = SavedPresets(), str(exc)
        keep = self._combo.currentIndex() if before is None else 0
        while self._combo.count() > self._app_presets:
            self._combo.removeItem(self._combo.count() - 1)
        if problem:
            self._add_line(t("Your presets cannot be read (point here to see why)"), problem)
        elif saved.presets:
            self._add_line(t("Your presets"), "")
        for preset in saved.presets:
            self._add(preset)
        found = next((i for i in range(self._combo.count()) if self._is_usable(i, wanted)), keep)
        self._combo.setCurrentIndex(found)
        self._update_delete()

    def _is_usable(self, index: int, name: str) -> bool:
        data = self._combo.itemData(index)
        return (
            isinstance(data, SavedPreset)
            and data.name.casefold() == name.casefold()
            and data.block_count == self._block_count
        )

    def _add_line(self, text: str, tip: str) -> None:
        """A title or a notice among the presets: it cannot be chosen."""
        self._combo.insertSeparator(self._combo.count())
        self._combo.addItem(text, None)
        self._turn_off_last(tip)

    def _add(self, preset: SavedPreset) -> None:
        self._combo.addItem(
            t("{name} ({blocks} blocks)", name=preset.name, blocks=preset.block_count), preset
        )
        if preset.block_count == self._block_count:
            item = self._items().item(self._combo.count() - 1)
            item.setToolTip(plain_tooltip(short_text(preset.weights)))
            return
        self._turn_off_last(
            t(
                "These weights were written for {saved} blocks, and the model here has {blocks}. "
                "Choose a model with {saved} blocks to use them.",
                saved=preset.block_count,
                blocks=self._block_count,
            )
        )

    def _turn_off_last(self, tip: str) -> None:
        item = self._items().item(self._combo.count() - 1)
        item.setEnabled(False)
        item.setToolTip(plain_tooltip(tip))

    def _items(self) -> QStandardItemModel:
        return cast(QStandardItemModel, self._combo.model())  # a QComboBox keeps its items in one

    def _update_delete(self) -> None:
        own = self.selected() is not None
        self.delete_button.setEnabled(own)
        self.delete_button.setToolTip(
            t("Delete the preset chosen in the list. The weights in the boxes stay.")
            if own
            else t("Choose one of your presets in the list to delete it.")
        )

    # -- saving and deleting ---------------------------------------------------------------------

    def _ask_name(self, proposed: str) -> str | None:
        name, accepted = QInputDialog.getText(
            self, t("Save as preset"), t("Name of the preset:"), text=proposed
        )
        return name if accepted else None

    def _save(self) -> None:
        now = self._weights_now()
        if now is None:
            return
        chosen = self.selected()
        name = self.ask_name(self._last_name or ("" if chosen is None else chosen.name))
        if name is None:
            self._last_name = ""
            return
        self._last_name = name
        try:
            preset = new_preset(name, *now)
            old = load_presets(self._path).named(preset.name)
            if old is not None and not self._may_replace(old, preset):
                self.said.emit(t("Not saved: the preset that was there is unchanged."), False)
                return
            save_preset(self._path, preset)
        except AnimaMergerError as exc:
            self.said.emit(str(exc), True)
            return
        self._last_name = ""
        self.refresh(preset.name)
        self.said.emit(
            t(
                "Preset {name} saved for {blocks} blocks: {weights}",
                name=repr(preset.name),
                blocks=preset.block_count,
                weights=short_text(preset.weights),
            ),
            False,
        )

    def _may_replace(self, old: SavedPreset, new: SavedPreset) -> bool:
        return self.confirm(
            t("Replace preset?"),
            t(
                "You already have a preset called {name}, for {old} blocks. Replace it with these "
                "weights, for {new} blocks? The old weights are lost.",
                name=repr(old.name),
                old=old.block_count,
                new=new.block_count,
            ),
        )

    def _delete(self) -> None:
        shown = self.selected()
        self.refresh()
        chosen = self.selected()
        if chosen != shown:
            self.said.emit(
                t(
                    "This preset was changed or deleted in another window: nothing was deleted "
                    "here. The list now shows your presets as they are."
                ),
                False,
            )
            return
        if chosen is None or not self.confirm(
            t("Delete preset?"),
            t(
                "Delete your preset {name}? Its weights are lost; the ones in the boxes stay.",
                name=repr(chosen.name),
            ),
        ):
            return
        try:
            delete_preset(self._path, chosen.name)
        except AnimaMergerError as exc:
            self.said.emit(str(exc), True)
            return
        self._combo.setCurrentIndex(0)
        self.refresh()
        self.said.emit(t("Preset {name} deleted.", name=repr(chosen.name)), False)
