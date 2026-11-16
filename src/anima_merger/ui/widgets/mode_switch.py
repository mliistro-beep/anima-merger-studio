"""Applies Simple and Advanced mode to the widgets that pages register as advanced."""

from collections.abc import Iterable
from dataclasses import dataclass

import shiboken6
from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtWidgets import QWidget

from anima_merger.viewmodel.modes import FieldModes, UiMode


@dataclass
class _Entry:
    """One registered widget (Qt state, so mutable): the field it belongs to and whether the
    page wants it shown (it is shown when the mode allows it as well)."""

    key: str
    widget: QWidget
    wanted: bool


class ModeController(QObject):
    """One per window. A page registers the widgets of a field with its key and whether it is
    advanced; Simple mode hides the advanced ones, Advanced restores them. A widget is shown
    only when the page wants it shown and the mode allows it: what the page hid stays hidden,
    and a widget the page shows in Simple mode is hidden again. Hiding keeps the value, so
    switching back and forth loses nothing."""

    mode_changed = Signal(object)  # the new UiMode

    def __init__(self, mode: UiMode = UiMode.SIMPLE, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._mode = mode
        self._fields = FieldModes()
        self._entries: dict[int, _Entry] = {}
        self._applying = False

    def mode(self) -> UiMode:
        return self._mode

    def widget_count(self) -> int:
        """How many widgets are registered (a destroyed one is dropped)."""
        return len(self._entries)

    def register(self, key: str, widgets: Iterable[QWidget], *, advanced: bool) -> None:
        """Register the widgets of one field (its label, its input, its help button...)."""
        self._fields = self._fields.register(key, advanced=advanced)
        for widget in widgets:
            entry_id = id(widget)
            if entry_id in self._entries:
                continue
            # A widget without a parent has not been placed yet: it is wanted, as Qt will show
            # it with its parent. One the page already hid is not.
            entry = _Entry(key, widget, widget.isWindow() or not widget.isHidden())
            self._entries[entry_id] = entry
            widget.installEventFilter(self)
            widget.destroyed.connect(lambda _=None, i=entry_id: self._entries.pop(i, None))
            self._sync(entry)

    def set_wanted(self, widget: QWidget, wanted: bool) -> None:
        """Show or hide a registered widget as the page wants. While the mode hides it, a
        direct `hide()` or `show()` cannot be seen (Qt sends nothing for a widget that is
        already hidden), so a page uses this to change what it wants then. An unregistered
        widget is simply shown or hidden."""
        entry = self._entries.get(id(widget))
        if entry is None:
            widget.setVisible(wanted)
            return
        entry.wanted = wanted
        self._sync(entry)

    def set_mode(self, mode: UiMode) -> None:
        if mode is self._mode:
            return
        self._mode = mode
        for entry in tuple(self._entries.values()):
            self._sync(entry)
        self.mode_changed.emit(mode)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt's name
        entry = self._entries.get(id(watched))
        if entry is None or self._applying:
            return False
        kind = event.type()
        if kind in (QEvent.Type.ShowToParent, QEvent.Type.HideToParent):
            entry.wanted = kind is QEvent.Type.ShowToParent
            self._sync(entry)  # a show the mode does not allow is undone at once
        elif kind is QEvent.Type.ParentChange:
            self._sync(entry)
        return False

    def _sync(self, entry: _Entry) -> None:
        """Make the widget visible exactly when the page wants it and the mode allows it."""
        widget = entry.widget
        if not shiboken6.isValid(widget):  # a page may have been deleted since
            return
        allowed = self._fields.is_visible(entry.key, self._mode)
        show = entry.wanted and allowed
        if show == (not widget.isHidden()):
            return
        if show and widget.isWindow():
            return  # not placed yet: showing it now would open a window of its own
        self._applying = True
        try:
            widget.setVisible(show)
        finally:
            self._applying = False
