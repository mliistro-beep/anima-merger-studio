"""The registry of pages: a page is added in `ui/pages.py` alone, not in the window."""

from PySide6.QtWidgets import QLabel, QWidget

from anima_merger.ui.pages import PAGE_KEYS, PAGES, PageContext, PageSpec

from .conftest import MakeWindow


def test_every_page_has_a_key_a_title_and_a_one_line_description() -> None:
    assert len(set(PAGE_KEYS)) == len(PAGES)
    for spec in PAGES:
        assert spec.key and spec.title
        assert spec.summary.endswith(".") and "\n" not in spec.summary


def test_the_built_pages_have_a_factory_and_the_others_use_the_placeholder() -> None:
    built = {spec.key for spec in PAGES if spec.factory is not None}

    assert built == {
        "merge",
        "bake",
        "lora-merge",
        "lora-resize",
        "extract",
        "analysis",
        "compatibility",
        "compat-fix",
        "convert",
        "preview",
        "library",
        "history",
        "queue",
        "settings",
    }


def test_a_page_added_to_the_registry_appears_without_touching_the_window(
    make_window: MakeWindow,
) -> None:
    def build(context: PageContext) -> QWidget:
        label = QLabel(f"extra page, settings at {context.settings_path.name}")
        label.setObjectName("extra")
        return label

    extra = PageSpec("extra", "Extra", "A page that only the registry knows.", build)

    window = make_window(specs=(*PAGES, extra))
    window.show_page("extra")

    page = window.stack.currentWidget()
    assert page is not None and page.objectName() == "extra"
    assert window.current_page_title() == "Extra"
    assert window.sidebar.count() == len(PAGES) + 1
    assert isinstance(page, QLabel) and "settings.json" in page.text()


def test_the_window_gives_the_factories_the_worker_and_the_settings_path(
    make_window: MakeWindow,
) -> None:
    seen: list[PageContext] = []

    def build(context: PageContext) -> QWidget:
        seen.append(context)
        return QWidget()

    window = make_window(specs=(PageSpec("x", "X", "Only one.", build),))

    assert seen[0].worker is window.worker
    assert seen[0].settings_path == window.settings_path
    assert window.sidebar.count() == 1
