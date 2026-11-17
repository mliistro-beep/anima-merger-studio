"""The registry of the pages of the window, in the order of the sidebar (PLAN.md, section 5).

A page is added here alone: a `PageSpec` with its key, title, one-line description and the
factory that builds it. The window builds whatever the registry lists, so it never changes for a
new page. A spec without a factory is a page not built yet: it shows the placeholder.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtWidgets import QWidget

from anima_merger.ui.bake_page import BakePage
from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.job_worker import JobWorker
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.placeholder_page import PlaceholderPage
from anima_merger.ui.queue_page import QueuePage
from anima_merger.ui.settings_page import SettingsPage
from anima_merger.ui.widgets.mode_switch import ModeController


@dataclass(frozen=True)
class PageContext:
    """What a page may need from the window when it is built."""

    worker: JobWorker
    settings_path: Path
    locale_name: Callable[[], str]
    modes: ModeController  # registers the advanced fields of a page
    language: Callable[[], str]  # the language of the explanation cards, read when needed


type PageFactory = Callable[[PageContext], QWidget]


@dataclass(frozen=True)
class PageSpec:
    key: str  # what is remembered between runs: never change one
    title: str  # the text of the sidebar
    summary: str  # one line on what the page does (shown while it is not built)
    factory: PageFactory | None = None  # None: not built yet

    def build(self, context: PageContext) -> QWidget:
        if self.factory is None:
            return PlaceholderPage(self.title, self.summary)
        return self.factory(context)


def _merge_page(context: PageContext) -> QWidget:
    return MergePage(context)


def _bake_page(context: PageContext) -> QWidget:
    return BakePage(context)


def _convert_page(context: PageContext) -> QWidget:
    return ConvertPage(context)


def _queue_page(context: PageContext) -> QWidget:
    return QueuePage(context.worker)


def _settings_page(context: PageContext) -> QWidget:
    return SettingsPage(context.settings_path, locale_name=context.locale_name)


PAGES: tuple[PageSpec, ...] = (
    PageSpec(
        "merge",
        "Merge",
        "Merge two or more checkpoints into one, with weights per block.",
        _merge_page,
    ),
    PageSpec(
        "bake",
        "Bake LoRA",
        "Apply one or more LoRA into a checkpoint.",
        _bake_page,
    ),
    PageSpec("lora-merge", "Merge LoRA", "Combine several LoRA into a single LoRA file."),
    PageSpec("extract", "Extract LoRA", "Make a LoRA from the difference between two checkpoints."),
    PageSpec("analysis", "Analysis", "Look inside a checkpoint or a LoRA, or compare two files."),
    PageSpec(
        "compatibility",
        "Compatibility",
        "Check whether LoRA fight each other, and fix the conflicts.",
    ),
    PageSpec("preview", "Preview", "Generate sample images and grids to see what a change does."),
    PageSpec(
        "convert",
        "Convert",
        "Change the precision, format or prefix of a file, or remap a LoRA to another generation.",
        _convert_page,
    ),
    PageSpec(
        "library", "LoRA Library", "Browse your LoRA with their trigger words, tags and previews."
    ),
    PageSpec("history", "History", "Find what you made before and bring back its settings."),
    PageSpec("queue", "Queue", "The jobs that wait, run or ended, with their log.", _queue_page),
    PageSpec("settings", "Settings", "Folders, graphics card and language.", _settings_page),
)
PAGE_KEYS = tuple(page.key for page in PAGES)
