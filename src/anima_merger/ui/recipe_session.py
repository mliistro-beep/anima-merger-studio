"""Loading a recipe into a page's form and watching the files it names, shared by the pages.

A recipe holds file names and hashes, never folders: the files are found by name, so a page must
say that they are not proved to be the same ones. `RecipeSession` reads the recipe in a background
call, hands it to the page to fill the form, and then compares the hash of each file found with
the recipe's, in the background, one call per file. A difference, a hash that could not be
computed and a block count that is not the one of the recipe are put in the message as notes, and
next to the field. The answer of a call counts only while the field still holds that file. The
calls of an older recipe are forgotten and released when another recipe is loaded.

The page gives the functions that differ (`RecipeKind`) and the parts it owns: the folders to
look in, the pickers that go with the sources (same order), how to fill the form and how to hash.
`message_changed(text, is_error)` is what the page shows; `loading_changed(bool)` says when the
form must be switched off (nothing typed is overwritten by the answer).
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Generic, TypeVar, cast

from PySide6.QtCore import QObject, Signal

from anima_merger.i18n import t
from anima_merger.ui.background_call import BackgroundCall
from anima_merger.ui.page_texts import problem_text, unexpected_loading_text
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.viewmodel.merge_recipe import (
    SourceRef,
    block_count_warning,
    hash_failed_text,
    hash_warning,
)

R = TypeVar("R")


@dataclass(frozen=True)
class RecipeKind(Generic[R]):  # noqa: UP046 - PySide's QObject meta class and PEP 695 do not mix
    """What differs between the recipes of two pages."""

    load: Callable[[str, tuple[Path, ...]], object]  # runs in a thread: R, or a failure raised
    accepts: Callable[[object], bool]  # whether the answer of `load` is an `R`
    sources: Callable[[R], Sequence[SourceRef]]  # the files the recipe names, in field order
    message: Callable[[R, Sequence[str]], str]  # what was loaded, with the notes added later


class RecipeSession(QObject, Generic[R]):  # noqa: UP046
    message_changed = Signal(str, bool)
    failed = Signal(object, str)  # the error a recipe could not be read with, and its text
    loading_changed = Signal(bool)

    def __init__(
        self,
        kind: RecipeKind[R],
        *,
        folders: Callable[[], tuple[Path, ...]],
        pickers: Callable[[], Sequence[ModelPicker]],
        apply: Callable[[R], None],
        hasher: Callable[[Path], str],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._kind = kind
        self._folders = folders
        self._pickers = pickers
        self._apply = apply
        self._hasher = hasher
        self._recipe: R | None = None
        self._notes: dict[str, str] = {}
        self._hash_calls: dict[int, BackgroundCall] = {}
        self._load_call = BackgroundCall(self)
        self._load_call.done.connect(self._on_loaded)

    def is_loading(self) -> bool:
        return self._load_call.is_running()

    def hash_call_count(self) -> int:
        """How many hash calls of the recipe loaded now are held (older ones are released)."""
        return len(self._hash_calls)

    def load(self, path: str) -> None:
        """Read the recipe of the file at `path` in a thread, then fill the form."""
        folders = self._folders()
        self._forget()
        self.message_changed.emit(t("Reading the recipe..."), False)
        self.loading_changed.emit(True)
        self._load_call.start(lambda: self._kind.load(path, folders))

    def _forget(self) -> None:
        self._recipe = None
        self._notes = {}
        for call in self._hash_calls.values():
            call.forget()
            call.deleteLater()
        self._hash_calls = {}

    def _on_loaded(self, result: object) -> None:
        self.loading_changed.emit(False)
        if not self._kind.accepts(result):
            text = problem_text(result, unexpected_loading_text())
            self.message_changed.emit(text, True)
            self.failed.emit(result, text)
            return
        recipe = cast("R", result)
        self._recipe = recipe
        self._apply(recipe)
        self._show()
        self._start_hashes(recipe)

    def _show(self) -> None:
        if self._recipe is not None:
            notes = tuple(text for _, text in sorted(self._notes.items()))
            self.message_changed.emit(self._kind.message(self._recipe, notes), False)

    def _start_hashes(self, recipe: R) -> None:
        for index, ref in enumerate(self._kind.sources(recipe)[: len(self._pickers())]):
            if ref.path is not None and ref.sha256 is not None:
                call = BackgroundCall(self)
                call.done.connect(partial(self._on_hash, index, call))
                self._hash_calls[index] = call
                call.start(partial(self._hasher, ref.path))

    def _on_hash(self, index: int, call: BackgroundCall, result: object) -> None:
        if self._hash_calls.get(index) is not call or self._recipe is None:
            return  # the call of a recipe that is not the one loaded now
        sources, pickers = self._kind.sources(self._recipe), self._pickers()
        if index >= len(pickers) or index >= len(sources):
            return
        ref, picker = sources[index], pickers[index]
        if ref.path is None or picker.path() != str(ref.path):
            return  # another file is in the field now: the answer is about the old one
        text = (
            hash_failed_text(ref, result)
            if isinstance(result, BaseException)
            else hash_warning(ref, str(result))
        )
        if text is None:
            return
        picker.set_warning(text)
        self._set_note(f"hash-{index}", text)
        self._show()

    def update_notes(self) -> None:
        """A file found with another block count than the recipe read is said in the message
        (the weights text is not converted silently); the notes of a field that holds another
        file now are dropped."""
        recipe = self._recipe
        if recipe is None:
            return
        before = dict(self._notes)
        pickers = self._pickers()
        for index, ref in enumerate(self._kind.sources(recipe)[: len(pickers)]):
            picker = pickers[index]
            count = picker.block_count()
            same_file = ref.path is not None and picker.path() == str(ref.path)
            warning = block_count_warning(ref, count) if same_file and count is not None else None
            self._set_note(f"count-{index}", warning)
            if not same_file:
                self._set_note(f"hash-{index}", None)
        if self._notes != before:
            self._show()

    def _set_note(self, key: str, text: str | None) -> None:
        if text is None:
            self._notes.pop(key, None)
        else:
            self._notes[key] = text
