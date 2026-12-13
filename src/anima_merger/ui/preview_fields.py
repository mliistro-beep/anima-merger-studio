"""The input fields of the Preview page, Image mode: they make a `PreviewForm` and show one.

Each row is a label, the input and a "?" with its card, registered with the mode controller.
Simple mode shows the checkpoint, the prompt and the negative, the LoRAs (file, strength and
trigger words, at most `MAX_PAGE_LORAS`), the ready-made size and the seed; the templates of the
prompt, a custom size, the steps, the CFG, the sampler, the flow shift, the image file and the
hashes are advanced. Under the fields the prompt that will be sent is shown as it is, with an
estimate of its length for the text encoder; a note lists the advanced values Simple mode hides.
"""

import secrets
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QWidget,
)

from anima_merger.i18n import N_, t
from anima_merger.preview.request import MAX_SEED, MAX_TEXT_TOKENS, SAMPLERS
from anima_merger.ui.operation_page import OperationFields
from anima_merger.ui.widgets.labels import plain_label
from anima_merger.ui.widgets.lora_list import LoraList, LoraListSettings
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker
from anima_merger.viewmodel.library_handoff import rows_with
from anima_merger.viewmodel.lora_row_checks import duplicate_row_notes
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_form import (
    DEFAULTS,
    MAX_PAGE_LORAS,
    PreviewForm,
    final_negative,
    final_prompt,
)
from anima_merger.viewmodel.preview_formats import CUSTOM, FORMATS
from anima_merger.viewmodel.preview_handoff import LoraHandoff, handoff_note, received
from anima_merger.viewmodel.preview_hidden import hidden_note
from anima_merger.viewmodel.preview_merge import TemporaryMerge, merge_summary
from anima_merger.viewmodel.preview_prompt import PLACEHOLDER, estimated_tokens
from anima_merger.viewmodel.preview_triggers import found_triggers
from anima_merger.viewmodel.preview_validation import prompt_notes, text_encoder_note

if TYPE_CHECKING:
    from anima_merger.ui.pages import PageContext

_AT_LIMIT = N_("This page takes at most {maximum} LoRAs. Remove one to add another.")
_ADD_TIP = N_("Add a LoRA at the end of the list.")
_NO_LAYOUT = N_("The block weights of a LoRA are not used by the preview.")
_TEXT_HEIGHT = 72  # pixels: about three lines of a prompt
_TEMPLATE_HINT = N_("optional, for example: masterpiece, {placeholder}, best quality")
_TEMPLATE_HELP = "generate.limit.prompt-template"
_CUSTOM_TITLE = N_("Custom (Advanced mode)")


def _count_text(count: int) -> str:
    return t(
        "{count} of {maximum} LoRAs; their trigger words go before the prompt.",
        count=count,
        maximum=MAX_PAGE_LORAS,
    )


def _list_settings(settings_path: Path) -> LoraListSettings:
    return LoraListSettings(
        "generate",
        MAX_PAGE_LORAS,
        t(_AT_LIMIT, maximum=MAX_PAGE_LORAS),
        t(_ADD_TIP),
        t(_NO_LAYOUT),
        _count_text,
        strength_only=True,
        with_triggers=True,
        file_note=text_encoder_note,
        find_triggers=lambda path: found_triggers(path, settings_path),
    )


def _text_box(name: str, placeholder: str) -> QPlainTextEdit:
    box = QPlainTextEdit()
    box.setAccessibleName(name)
    box.setPlaceholderText(placeholder)
    box.setTabChangesFocus(True)
    box.setFixedHeight(_TEXT_HEIGHT)
    return box


def _select(combo: QComboBox, data: str) -> None:
    index = combo.findData(data)
    if index >= 0:
        combo.setCurrentIndex(index)


class PreviewFields(OperationFields):
    PAGE_KEY = "preview"

    def __init__(self, context: "PageContext", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._context = context
        self._loading = True  # nothing is announced while the fields are built
        self._rows: dict[str, list[QWidget]] = {}
        self._grid = QGridLayout(self)
        self._grid.setColumnStretch(1, 1)
        self._merge: TemporaryMerge | None = None
        self._handed: frozenset[str] = frozenset()  # the files the hand-over line is about
        self._source_shown = True  # the mode shows a source (Explore has its own list)
        self._build_model()
        self._build_merge()
        self._build_texts()
        self._build_loras()
        self._build_image()
        self._build_values()
        self._build_output()
        self._build_sent()
        self._loading = False
        context.modes.mode_changed.connect(lambda _mode: self._refresh())
        self._refresh()

    # -- reading ------------------------------------------------------------------------------

    def current_form(self) -> PreviewForm:
        return PreviewForm(
            checkpoint=self.checkpoint.path(),
            prompt=self.prompt_edit.toPlainText(),
            negative=self.negative_edit.toPlainText(),
            prompt_template=self.prompt_template_edit.text(),
            negative_template=self.negative_template_edit.text(),
            loras=self.lora_list.rows(),
            seed=self.seed_edit.text(),
            size_format=str(self.format_combo.currentData()),
            width=self.width_edit.text(),
            height=self.height_edit.text(),
            steps=self.steps_edit.text(),
            cfg=self.cfg_edit.text(),
            sampler=str(self.sampler_combo.currentData()),
            flow_shift=self.flow_shift_edit.text(),
            out=self.output.path(),
            no_hash=self.no_hash_check.isChecked(),
            merge=self._merge,
        )

    def checkpoint_count(self) -> int | None:
        return self.checkpoint.block_count()

    def lora_counts(self) -> tuple[int | None, ...]:
        return self.lora_list.block_counts()

    def pickers(self) -> list[ModelPicker]:
        return [self.checkpoint, *self.lora_list.pickers()]

    def is_reading(self) -> bool:
        """Whether a file of the form is still being read."""
        return any(picker.is_reading() for picker in self.pickers())

    # -- filling ------------------------------------------------------------------------------

    def set_form(self, form: PreviewForm) -> None:
        """Show `form` (the one remembered from the last run); one change is announced."""
        self._loading = True
        try:
            self.checkpoint.set_path(form.checkpoint)
            self.prompt_edit.setPlainText(form.prompt)
            self.negative_edit.setPlainText(form.negative)
            self.prompt_template_edit.setText(form.prompt_template)
            self.negative_template_edit.setText(form.negative_template)
            self.lora_list.set_rows(form.loras)
            self.seed_edit.setText(form.seed)
            _select(self.format_combo, form.size_format)
            self.width_edit.setText(form.width)
            self.height_edit.setText(form.height)
            self.steps_edit.setText(form.steps)
            self.cfg_edit.setText(form.cfg)
            _select(self.sampler_combo, form.sampler)
            self.flow_shift_edit.setText(form.flow_shift)
            self.output.set_path(form.out)
            self.no_hash_check.setChecked(form.no_hash)
        finally:
            self._loading = False
        self._refresh()
        self.changed.emit()

    def receive_loras(self, sent: LoraHandoff) -> None:
        """Show these LoRAs of another page instead of the list, with a line that says what was
        not carried; the line goes when one of the files leaves the list."""
        got = received(self.lora_list.rows(), sent, self.lora_list.awaiting_words())
        self._handed = frozenset()
        self.lora_list.set_rows(got.rows, propose=got.propose)
        self._handed = self._lora_paths()
        self._show_note(self.handoff_label, handoff_note(sent))
        self._show_note(self.picture_label, "")

    def say_picture(self, note: str) -> None:
        """Show `note` in the line about the picture, the form unchanged."""
        self._show_note(self.picture_label, note)

    def receive_picture(self, form: PreviewForm, note: str) -> None:
        """Show `form`, made from the settings of a picture, with the line that says what was
        filled and what was not (it stays until another picture or hand-over comes)."""
        self._handed = frozenset()
        self.set_form(form)
        self.set_merge(form.merge)
        self._show_note(self.handoff_label, "")
        self._show_note(self.picture_label, note)

    def add_lora(self, path: Path) -> bool:
        """Add the LoRA at `path` to the list (in its first empty row, else at the end), its
        trigger words looked for; a file already there stays as it is. False: the list is full."""
        current = self.lora_list.rows()
        rows = rows_with(current, path, MAX_PAGE_LORAS)
        if rows is None:
            return False
        if rows != current:
            added = next(i for i, row in enumerate(rows) if row.path == str(path))
            propose = tuple(sorted({*self.lora_list.awaiting_words(), added}))
            self.lora_list.set_rows(rows, propose=propose)
        return True

    def _lora_paths(self) -> frozenset[str]:
        return frozenset(row.path for row in self.lora_list.rows())

    def show_checkpoint(self, shown: bool) -> None:
        """Show the source of the images (the Checkpoint row, or the temporary merge), or not
        (the Explore mode merges checkpoints of its own)."""
        self._source_shown = shown
        self._show_source()

    def set_merge(self, merge: TemporaryMerge | None) -> None:
        """Make the images from a temporary merge (from the Merge page), or from the checkpoint
        again (None); one change is announced."""
        self._merge = merge
        self.merge_label.setText("" if merge is None else merge_summary(merge))
        self._show_source()
        self._on_change()

    def _show_source(self) -> None:
        merging = self._merge is not None
        for widget in self._rows["checkpoint"]:
            self._context.modes.set_wanted(widget, self._source_shown and not merging)
        for widget in self._rows["merge"]:
            self._context.modes.set_wanted(widget, self._source_shown and merging)

    def show_image_file(self, shown: bool) -> None:
        """Show the Image file row (the Image mode) or not (a grid gets a folder instead)."""
        for widget in self._rows["out"]:
            self._context.modes.set_wanted(widget, shown)

    def new_seed(self) -> None:
        """A random seed in the field (a new start noise for the next image)."""
        self.seed_edit.setText(str(secrets.randbelow(MAX_SEED + 1)))

    # -- building -----------------------------------------------------------------------------

    def _build_model(self) -> None:
        self.checkpoint = ModelPicker(
            t("Checkpoint"), "checkpoint", settings_path=self._context.settings_path
        )
        self.checkpoint.picker.edit.textChanged.connect(self._on_change)
        self.checkpoint.block_count_changed.connect(lambda _count: self._on_change())
        self.checkpoint.cleared.connect(self._on_change)
        self._row("checkpoint", t("Checkpoint"), self.checkpoint, "generate.model", advanced=False)

    def _build_merge(self) -> None:
        self.merge_label = plain_label(wrap=True)
        self.use_checkpoint_button = QPushButton(t("Use a checkpoint"))
        self.use_checkpoint_button.setToolTip(
            t("Leave the temporary merge and make the images from the Checkpoint field again.")
        )
        self.use_checkpoint_button.clicked.connect(lambda: self.set_merge(None))
        self.merge_box = QWidget()
        row = QHBoxLayout(self.merge_box)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.merge_label, 1)
        row.addWidget(self.use_checkpoint_button)
        self._row("merge", t("Model"), self.merge_box, "generate.merge", advanced=False)

    def _build_texts(self) -> None:
        self.prompt_edit = _text_box(
            t("Prompt"), t("What the image should show, for example: 1girl, smile")
        )
        self.negative_edit = _text_box(
            t("Negative prompt"), t("What to keep out of the image (optional)")
        )
        for box in (self.prompt_edit, self.negative_edit):
            box.textChanged.connect(self._on_change)
        self._row("prompt", t("Prompt"), self.prompt_edit, "generate.prompt", advanced=False)
        self._row(
            "negative",
            t("Negative prompt"),
            self.negative_edit,
            "generate.negative",
            advanced=False,
        )
        hint = t(_TEMPLATE_HINT, placeholder=PLACEHOLDER)
        self.prompt_template_edit = self._line(t("Prompt template"), hint)
        self.negative_template_edit = self._line(t("Negative template"), hint)
        self._row(
            "prompt-template",
            t("Prompt template"),
            self.prompt_template_edit,
            _TEMPLATE_HELP,
            advanced=True,
        )
        self._row(
            "negative-template",
            t("Negative template"),
            self.negative_template_edit,
            _TEMPLATE_HELP,
            advanced=True,
        )

    def _line(self, name: str, placeholder: str) -> QLineEdit:
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        edit.setAccessibleName(name)
        edit.textChanged.connect(self._on_change)
        return edit

    def _build_loras(self) -> None:
        self.lora_list = LoraList(
            self._context.language,
            self._context.modes,
            _list_settings(self._context.settings_path),
            settings_path=self._context.settings_path,
        )
        self.lora_list.changed.connect(self._on_change)
        self._grid.addWidget(plain_label(t("LoRAs"), bold=True), self._grid.rowCount(), 0)
        self._grid.addWidget(self.lora_list, self._grid.rowCount(), 0, 1, 3)
        self.duplicate_label = self._note("duplicates")
        self.handoff_label = self._note("handoff")
        self.picture_label = self._note("picture")

    def _build_image(self) -> None:
        self.format_combo = QComboBox()
        self.format_combo.setAccessibleName(t("Size of the image"))
        for item in FORMATS:
            self.format_combo.addItem(t(item.title), item.key)
        self.format_combo.addItem(t(_CUSTOM_TITLE), CUSTOM)
        self.format_combo.currentIndexChanged.connect(self._on_change)
        self._row(
            "size", t("Size"), self.format_combo, "generate.limit.size-format", advanced=False
        )
        self.seed_edit = self._line(t("Seed"), str(DEFAULTS.seed))
        self.random_seed_button = QPushButton(t("Random seed"))
        self.random_seed_button.setToolTip(t("Put a random seed in the field: a new image."))
        self.random_seed_button.clicked.connect(self.new_seed)
        seed_box = QWidget()
        seed_row = QHBoxLayout(seed_box)
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_row.addWidget(self.seed_edit, 1)
        seed_row.addWidget(self.random_seed_button)
        self._row("seed", t("Seed"), seed_box, "generate.seed", advanced=False)

    def _number(self, key: str, text: str, default: str, help_key: str) -> QLineEdit:
        edit = self._line(text, default)
        self._row(key, text, edit, help_key, advanced=True)
        return edit

    def _build_values(self) -> None:
        self.width_edit = self._number("width", t("Width"), str(DEFAULTS.width), "generate.width")
        self.height_edit = self._number(
            "height", t("Height"), str(DEFAULTS.height), "generate.height"
        )
        self.steps_edit = self._number("steps", t("Steps"), str(DEFAULTS.steps), "generate.steps")
        self.cfg_edit = self._number("cfg", t("CFG"), f"{DEFAULTS.cfg:g}", "generate.cfg")
        self.sampler_combo = QComboBox()
        self.sampler_combo.setAccessibleName(t("Sampler"))
        self.sampler_combo.addItem(t("Default ({name})", name=DEFAULTS.sampler), "")
        for name in SAMPLERS:
            self.sampler_combo.addItem(name, name)
        self.sampler_combo.currentIndexChanged.connect(self._on_change)
        self._row("sampler", t("Sampler"), self.sampler_combo, "generate.sampler", advanced=True)
        self.flow_shift_edit = self._number(
            "flow-shift", t("Flow shift"), f"{DEFAULTS.flow_shift:g}", "generate.flow-shift"
        )

    def _build_output(self) -> None:
        self.output = PathPicker(
            t("Image file"),
            "save",
            t("Empty: the app names it in the folder of the images"),
            t("PNG images (*.png)"),
        )
        self.output.edit.textChanged.connect(self._on_change)
        self._row("out", t("Image file"), self.output, "generate.out", advanced=True)
        self.no_hash_check = QCheckBox(t("Do not compute the hashes of the files"))
        self.no_hash_check.toggled.connect(self._on_change)
        self._row("no-hash", "", self.no_hash_check, "generate.no-hash", advanced=True)

    def _build_sent(self) -> None:
        self.sent_view = QPlainTextEdit()
        self.sent_view.setReadOnly(True)
        self.sent_view.setAccessibleName(t("The prompt that is sent"))
        self.sent_view.setFixedHeight(_TEXT_HEIGHT)
        self._row("sent", t("Sent"), self.sent_view, "generate.limit.token-limit", advanced=False)
        self.tokens_label = self._note("tokens")
        self.prompt_note = self._note("prompt-note")
        self.hidden_note = self._note("hidden-note")

    # -- reacting -----------------------------------------------------------------------------

    def _on_change(self, *_unused: object) -> None:
        if self._loading:
            return
        self._refresh()
        self.changed.emit()

    def _sent_text(self, form: PreviewForm) -> str:
        prompt, negative = final_prompt(form), final_negative(form)
        if not negative:
            return prompt
        return t("{prompt}\nNegative: {negative}", prompt=prompt, negative=negative)

    def _refresh(self) -> None:
        form = self.current_form()
        custom = form.size_format == CUSTOM
        self.width_edit.setEnabled(custom)
        self.height_edit.setEnabled(custom)
        sent = self._sent_text(form)
        if self.sent_view.toPlainText() != sent:
            self.sent_view.setPlainText(sent)
        prompt = final_prompt(form)
        tokens = t(
            "About {tokens} of {limit} tokens (an estimate).",
            tokens=estimated_tokens(prompt),
            limit=MAX_TEXT_TOKENS,
        )
        self._show_note(self.tokens_label, tokens if prompt else "")
        self._show_note(self.prompt_note, " ".join(prompt_notes(form)))
        simple = self._context.modes.mode() is UiMode.SIMPLE
        self._show_note(self.hidden_note, hidden_note(form) if simple else "")
        self._show_note(self.duplicate_label, " ".join(duplicate_row_notes(form.loras)))
        if not self._handed or not self._handed <= self._lora_paths():
            self._handed = frozenset()
            self._show_note(self.handoff_label, "")
