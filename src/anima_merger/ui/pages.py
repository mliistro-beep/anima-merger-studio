"""The registry of the pages of the window, in the order of the sidebar (PLAN.md, section 5).

A page is added here alone: a `PageSpec` with its key, title, one-line description and the
factory that builds it. The window builds whatever the registry lists, so it never changes for a
new page. A spec without a factory is a page not built yet: it shows the placeholder.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QWidget

from anima_merger.i18n import N_, t
from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.bake_page import BakePage
from anima_merger.ui.compat_fix_page import CompatFixPage
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.convert_page import CONVERT_SUMMARY, CONVERT_TITLE, ConvertPage
from anima_merger.ui.history_page import HistoryPage
from anima_merger.ui.job_worker import JobWorker
from anima_merger.ui.library_page import LibraryPage
from anima_merger.ui.lora_extract_page import LoraExtractPage
from anima_merger.ui.lora_merge_page import LoraMergePage
from anima_merger.ui.lora_resize_page import LoraResizePage
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.placeholder_page import PlaceholderPage
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.ui.queue_page import QueuePage
from anima_merger.ui.settings_page import SettingsPage
from anima_merger.ui.widgets.mode_switch import ModeController
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_handoff import FixPair
from anima_merger.viewmodel.library_handoff import SendTarget
from anima_merger.viewmodel.merge_form import MergeForm
from anima_merger.viewmodel.preview_explore_form import ExploreForm
from anima_merger.viewmodel.preview_handoff import LoraHandoff


@dataclass(frozen=True)
class PageContext:
    """What a page may need from the window when it is built."""

    worker: JobWorker
    settings_path: Path
    locale_name: Callable[[], str]
    modes: ModeController  # registers the advanced fields of a page
    language: Callable[[], str]  # the language of the explanation cards, read when needed
    # Show the Merge LoRA page with these LoRA rows (the other choices of that page stay);
    # "" when done, else why nothing was changed
    use_in_lora_merge: Callable[[tuple[BakeLoraRow, ...]], str] = lambda _rows: ""
    # Show the Fix conflict page with these two LoRAs (its other choices stay); "" or why not
    use_in_compat_fix: Callable[[FixPair], str] = lambda _pair: ""
    # Show the Compatibility page, LoRAs mode, with these rows to measure; "" or why not
    check_in_compat: Callable[[tuple[BakeLoraRow, ...]], str] = lambda _rows: ""
    # Show the Runtime and models window (the runtime and the models of the previews)
    open_runtime: Callable[[], object] | None = None
    # The window's QSettings, where a page may remember its form between runs (None: nothing
    # is remembered)
    store: QSettings | None = None
    # Show the Merge page with the merge of an image of an exploration (the options of the run
    # and the weight seed of the image; its other choices stay); "" or why not
    use_in_merge: Callable[[ExploreForm, int], str] = lambda _form, _seed: ""
    # Show the Preview page with the merge of the Merge page as a temporary merge (the form and
    # the block counts of its models); "" or why not
    try_in_preview: Callable[[MergeForm, tuple[int | None, ...]], str] = lambda _f, _c: ""
    # Show the Preview page, in the Image mode, with these two LoRAs instead of its list (it asks
    # before other LoRAs are lost; its other choices stay); "" or why not
    loras_in_preview: Callable[[LoraHandoff], str] = lambda _pair: ""
    # Show the Settings page with the Images folder field ready to be changed
    change_images_folder: Callable[[], object] = lambda: None
    # Show the Settings page at the folders of the LoRA Library
    change_library_folders: Callable[[], object] = lambda: None
    # Hand a LoRA of the Library to the Preview, Analysis, Compatibility or Convert page, shown;
    # "" or why nothing was changed
    send_from_library: Callable[[SendTarget, Path], str] = lambda _target, _path: ""
    # Load the model written by an operation of the History (its command, the file) into the
    # page of that operation and show it; "" or why nothing was changed
    load_from_history: Callable[[str, Path], str] = lambda _command, _path: ""
    # Fill the Preview page, Image mode, with the settings of the picture at this path (read off
    # the window's thread; it asks before a written prompt or LoRAs are lost) and show it;
    # "" or why nothing was changed
    picture_in_preview: Callable[[Path], str] = lambda _path: ""
    # Show the page with this key (a key of `PAGES`)
    show_page: Callable[[str], object] = lambda _key: None
    # Show the Compatibility page, epochs mode, with these epochs of a training of the Library
    # (Analyze all epochs); "" or why nothing was changed
    compare_epochs: Callable[[tuple[Path, ...]], str] = lambda _paths: ""


type PageFactory = Callable[[PageContext], QWidget]


# The groups of the sidebar (M5r1): what a page works on.
MODELS_GROUP = N_("Models")
CHECKS_GROUP = N_("Checks")
ARCHIVE_GROUP = N_("Archive")


@dataclass(frozen=True)
class PageSpec:
    key: str  # what is remembered between runs: never change one
    title: str  # the text of the sidebar, an `N_` text: `t` translates it when it is shown
    summary: str  # one line on what the page does (an `N_` text, shown while it is not built)
    factory: PageFactory | None = None  # None: not built yet
    group: str = ""  # the title of its group in the sidebar (an `N_` text); empty for none

    def build(self, context: PageContext) -> QWidget:
        if self.factory is None:
            return PlaceholderPage(t(self.title), t(self.summary))
        return self.factory(context)


def _merge_page(context: PageContext) -> QWidget:
    return MergePage(context)


def _bake_page(context: PageContext) -> QWidget:
    return BakePage(context)


def _lora_merge_page(context: PageContext) -> QWidget:
    return LoraMergePage(context)


def _lora_resize_page(context: PageContext) -> QWidget:
    return LoraResizePage(context)


def _lora_extract_page(context: PageContext) -> QWidget:
    return LoraExtractPage(context)


def _analysis_page(context: PageContext) -> QWidget:
    return AnalysisPage(context)


def _compat_page(context: PageContext) -> QWidget:
    return CompatPage(context)


def _compat_fix_page(context: PageContext) -> QWidget:
    return CompatFixPage(context)


def _convert_page(context: PageContext) -> QWidget:
    return ConvertPage(context)


def _preview_page(context: PageContext) -> QWidget:
    return PreviewPage(context)


def _queue_page(context: PageContext) -> QWidget:
    return QueuePage(context.worker, context.language)


def _settings_page(context: PageContext) -> QWidget:
    return SettingsPage(
        context.settings_path,
        locale_name=context.locale_name,
        open_runtime=context.open_runtime,
        language=context.language,
    )


def _library_page(context: PageContext) -> QWidget:
    return LibraryPage(context)


def _history_page(context: PageContext) -> QWidget:
    return HistoryPage(context)


PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        "merge",
        N_("Merge"),
        N_("Merge two or more checkpoints into one, with weights per block."),
        _merge_page,
        group=MODELS_GROUP,
    ),
    PageSpec(
        "bake",
        N_("Bake LoRA"),
        N_("Apply one or more LoRA into a checkpoint."),
        _bake_page,
        group=MODELS_GROUP,
    ),
    PageSpec(
        "lora-merge",
        N_("Merge LoRA"),
        N_("Combine several LoRA into a single LoRA file."),
        _lora_merge_page,
        group=MODELS_GROUP,
    ),
    PageSpec(
        "lora-resize",
        N_("Resize LoRA"),
        N_("Lower the rank of a LoRA to get a smaller file."),
        _lora_resize_page,
        group=MODELS_GROUP,
    ),
    PageSpec(
        "extract",
        N_("Extract LoRA"),
        N_("Make a LoRA from the difference between two checkpoints."),
        _lora_extract_page,
        group=MODELS_GROUP,
    ),
    PageSpec(
        "convert",
        CONVERT_TITLE,
        CONVERT_SUMMARY,
        _convert_page,
        group=MODELS_GROUP,
    ),
    PageSpec(
        "analysis",
        N_("Analysis"),
        N_("Look inside a checkpoint or a LoRA, or compare two checkpoints."),
        _analysis_page,
        group=CHECKS_GROUP,
    ),
    PageSpec(
        "compatibility",
        N_("Compatibility"),
        N_("Check whether LoRA fight each other, and send a pair to Fix conflict."),
        _compat_page,
        group=CHECKS_GROUP,
    ),
    PageSpec(
        "compat-fix",
        N_("Fix conflict"),
        N_("Write a LoRA again without the part it has in common with another one."),
        _compat_fix_page,
        group=CHECKS_GROUP,
    ),
    PageSpec(
        "preview",
        N_("Preview"),
        N_("Generate sample images and grids to see what a change does."),
        _preview_page,
        group=CHECKS_GROUP,
    ),
    PageSpec(
        "library",
        N_("LoRA Library"),
        N_("Browse your LoRA with their trigger words, tags and previews."),
        _library_page,
        group=ARCHIVE_GROUP,
    ),
    PageSpec(
        "history",
        N_("History"),
        N_("Find what you made before and bring back its settings."),
        _history_page,
        group=ARCHIVE_GROUP,
    ),
    PageSpec(
        "queue",
        N_("Queue"),
        N_("The jobs that wait, run or ended, with their log."),
        _queue_page,
        group=ARCHIVE_GROUP,
    ),
    PageSpec(
        "settings",
        N_("Settings"),
        N_("Folders, graphics card and language."),
        _settings_page,
    ),
)
PAGE_KEYS = tuple(page.key for page in PAGES)
