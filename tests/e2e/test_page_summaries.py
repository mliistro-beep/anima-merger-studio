"""Remap is found by name (M4.10g2, idea 4): the sidebar names it, each page tells what it does
when the pointer rests on its entry, and the Convert page says it at the top."""

from PySide6.QtCore import Qt

from anima_merger.i18n import t
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.pages import PAGES

from .helpers import label_texts


def test_the_sidebar_names_remap(window: MainWindow) -> None:
    window.show_page("convert")

    assert window.current_page_title() == "Convert and remap"


def test_every_sidebar_entry_tells_what_its_page_does(window: MainWindow) -> None:
    tips = [
        window.sidebar.item(row).data(Qt.ItemDataRole.ToolTipRole)
        for row in range(window.sidebar.count())
    ]

    assert tips == [t(spec.summary) for spec in PAGES]
    assert all(tip for tip in tips)


def test_the_convert_entry_says_which_way_a_lora_is_remapped(window: MainWindow) -> None:
    row = [spec.key for spec in PAGES].index("convert")

    tip = window.sidebar.item(row).toolTip()

    assert "remap a LoRA to a larger generation" in tip
    assert "from 28 to 40 blocks" in tip


def test_the_convert_page_says_what_it_does_at_the_top(window: MainWindow) -> None:
    window.show_page("convert")
    page = window.stack.currentWidget()
    assert page is not None

    text = "\n".join(label_texts(page))

    assert "Convert and remap" in text
    assert "remap a LoRA to a larger generation" in text
