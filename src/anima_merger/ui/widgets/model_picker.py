"""A model field: path, Browse (only `.safetensors`), and what the file is, read from its header.

The header is read in a background call (`ui.background_call`) through
`core.inspect.inspect_file` (never tensors), so a slow disk cannot freeze the window. A field
follows one read at a time: the answer for the latest path counts, an older one is dropped. As
soon as the text of the field differs from the text last looked at, the field says it knows no
block count (`block_count()` is None and `cleared` is emitted), so a page never runs with the
count of a file that is no longer the one in the field. The words come from
`viewmodel.model_summary`.

With `settings_path` the field has the Recent button. A file is remembered when the user chose it
in this field (Browse, typed, Recent) and its header says it can be used here; a path put by the
app (a remembered form, a recipe, another page) is not.
"""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from anima_merger.core.errors import AnimaMergerError
from anima_merger.core.inspect import FileReport, inspect_file
from anima_merger.i18n import N_, current_language, t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.ui.widgets.recent_files import RecentButton
from anima_merger.ui.widgets.styles import ERROR_STYLE, WARNING_STYLE
from anima_merger.viewmodel.model_summary import (
    Expect,
    FileFacts,
    ModelPathError,
    ModelSummary,
    check_model_path,
    file_facts,
    summarize,
)
from anima_merger.viewmodel.path_text import expand_home

FILE_FILTER = N_("Safetensors models (*.safetensors)")
_READING_TEXT = N_("Reading the file header...")
_READ_FAILED = N_(
    "The file could not be read ({problem}). Check that it is still there and that you may "
    "open it, then choose it again."
)
_READ_NO_ANSWER = N_(
    "The file could not be read (the read ended without an answer). Check that it is still "
    "there and that you may open it, then choose it again."
)


def _describe(failure: BaseException) -> str:
    """What went wrong in words: the kind of exception and its text when it has one."""
    if isinstance(failure, AnimaMergerError):
        return str(failure)
    detail = (failure.strerror if isinstance(failure, OSError) else None) or str(failure)
    name = type(failure).__name__
    return f"{name}: {detail}" if detail else name


class ModelPicker(QWidget):
    block_count_changed = Signal(int)  # a usable file: its block count (a lower bound for a LoRA)
    cleared = Signal()  # the block count that was known is not any more (once per change)
    summary_changed = Signal(object)  # the ModelSummary shown
    facts_changed = Signal()  # what `facts()` says is not what it said (a read ended, or a drop)

    def __init__(
        self,
        label: str,
        expect: Expect = "any",
        parent: QWidget | None = None,
        *,
        language: Callable[[], str] = current_language,
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._expect: Expect = expect
        self._block_count: int | None = None
        self._facts: FileFacts | None = None
        self.picker = PathPicker(label, "file", t("Choose a .safetensors file"), t(FILE_FILTER))
        self.summary_label = plain_label(wrap=True)
        self.warning_label = plain_label(wrap=True)
        self.warning_label.setStyleSheet(WARNING_STYLE)
        self.warning_label.setVisible(False)
        self._shown_text: str | None = None  # the text whose file was last looked at
        self._path: Path | None = None  # the file of the latest read
        self._chosen_here = False  # the user chose that file in this field
        self.recent_button: RecentButton | None = None
        if settings_path is not None:
            self.recent_button = RecentButton(settings_path, expect, label)
            self.recent_button.chosen.connect(self.picker.choose)
            self.picker.add_button(self.recent_button)
        self.picker.path_changed.connect(self._on_path_chosen)
        self.picker.browsed.connect(self._on_browsed)
        self.picker.edit.textChanged.connect(self._on_text_edited)
        self._call = BackgroundCall(self)
        self._call.done.connect(self._on_read)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.picker)
        summary_row = QHBoxLayout()
        summary_row.addWidget(self.summary_label, 1)
        # what the summary says (generation, blocks, "at least" for a LoRA) is in this card
        summary_row.addWidget(HelpButton("anima.limit.generations", language))
        layout.addLayout(summary_row)
        layout.addWidget(self.warning_label)

    def path(self) -> str:
        return self.picker.path()

    def block_count(self) -> int | None:
        """The block count of the usable file shown, else None (also while the field holds a
        text whose file has not been read yet)."""
        return self._block_count

    def facts(self) -> FileFacts | None:
        """The facts of the usable file shown (kind, format, prefix...), else None (also while
        the field holds a text whose file has not been read yet)."""
        return self._facts

    def is_reading(self) -> bool:
        """Whether a header read of this field is still running."""
        return self._call.is_running()

    def set_warning(self, text: str) -> None:
        """Show a warning under the field (empty: none). A new path takes it away."""
        self.warning_label.setText(text)
        self.warning_label.setVisible(bool(text))

    def set_path(self, text: str) -> None:
        """Show `text` in the field and look at the file (once per text: leaving the field
        again without a change does not read the file again). A leading `~` is the home
        folder, as when it is typed."""
        text = expand_home(text)
        if text == self._shown_text:
            return
        self._forget_file()
        self._shown_text = text
        if self.picker.path() != text:
            self.picker.set_path(text)
        if not text.strip():
            self._show(None, "")
            return
        try:
            path = check_model_path(text)
        except ModelPathError as problem:
            self._show(None, str(problem), error=True)
            return
        self.summary_label.setStyleSheet("")
        self.summary_label.setText(t(_READING_TEXT))
        self._path = path
        self._call.start(lambda: inspect_file(str(path)))

    def _on_path_chosen(self, text: str) -> None:
        is_new = expand_home(text) != self._shown_text  # else the field was only left
        self.set_path(text)
        if is_new:
            self._chosen_here = True

    def _on_browsed(self, _path: str) -> None:
        """Chosen on purpose, also when it is the file the app had put there (read already)."""
        self._chosen_here = True
        self._remember(self._facts)

    def _on_text_edited(self, text: str) -> None:
        """The text no longer names the file that was looked at: nothing is known about it."""
        if text != self._shown_text:
            self._shown_text = None
            self._forget_file()

    def _forget_file(self) -> None:
        """Drop the read in flight, the warning and the block count of the file before."""
        self._call.forget()
        self._chosen_here = False
        self.set_warning("")
        previous = self._block_count
        self._block_count = None
        if previous is not None:
            self.cleared.emit()
        if self._facts is not None:
            self._facts = None
            self.facts_changed.emit()

    def _on_read(self, result: object) -> None:
        if not isinstance(result, FileReport):
            if isinstance(result, BaseException):
                text = t(_READ_FAILED, problem=_describe(result))
            else:
                text = t(_READ_NO_ANSWER)
            self._show(None, text, error=True)
            return
        summary = summarize(result, self._expect)
        facts = file_facts(result) if summary.ok else None
        self._show(summary, summary.text, error=not summary.ok, report_facts=facts)
        self._remember(facts)

    def _remember(self, facts: FileFacts | None) -> None:
        if facts is None or self._path is None or self.recent_button is None:
            return
        if self._chosen_here:
            self.recent_button.remember("lora" if facts.is_lora else "checkpoint", self._path)

    def _show(
        self,
        summary: ModelSummary | None,
        text: str,
        *,
        error: bool = False,
        report_facts: FileFacts | None = None,
    ) -> None:
        self.summary_label.setText(text)
        self.summary_label.setStyleSheet(ERROR_STYLE if error else "")
        if error:
            self._shown_text = None  # the same path may be chosen again once the file is fixed
        usable = summary is not None and summary.ok
        self._block_count = summary.block_count if summary is not None and usable else None
        self._facts = report_facts
        if summary is not None:
            self.summary_changed.emit(summary)
        if self._block_count is not None:
            self.block_count_changed.emit(self._block_count)
        self.facts_changed.emit()
