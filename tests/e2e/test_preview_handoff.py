"""The Compatibility and Fix conflict pages hand two LoRAs to the Preview page."""

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.compat_fix_form import CompatFixForm
from anima_merger.viewmodel.preview_grid_memory import (
    BLOCKS_MODE,
    EXPLORE_MODE,
    GRID_MODE,
    IMAGE_MODE,
)
from tests.unit.bake_helpers import make_checkpoint
from tests.unit.compat_cli_helpers import collide_in
from tests.unit.compat_helpers import factors_lora

from .compat_fix_helpers import compat_fix_page_of, fill, make_pair
from .conftest import MakeWindow
from .helpers import wait_until
from .merge_helpers import FakeMerge
from .preview_helpers import generate_child, preview_page_of, settle, tags_metadata, wait_job


def make_loras(folder: Path, count: int = 2) -> tuple[Path, ...]:
    """LoRAs with their trigger word (a, b, ...) in the metadata."""
    fns = (*collide_in(range(14, 19)), collide_in(range(2, 5))[0])
    return tuple(
        factors_lora(folder, f"{name}.safetensors", fn, metadata=tags_metadata(f"{name}word"))
        for name, fn in list(zip("abc", fns, strict=True))[:count]
    )


def compat_of(window: MainWindow) -> CompatPage:
    page = window._pages["compatibility"]
    assert isinstance(page, CompatPage)
    return page


def checked(window: MainWindow, *rows: BakeLoraRow) -> CompatPage:
    page = compat_of(window)
    window.show_page("compatibility")
    page.fields.set_rows(rows)
    wait_until(lambda: not page.fields.is_reading() and not page.is_checking_form())
    page.run_button.click()
    wait_until(lambda: not page.is_running())
    assert page.result is not None
    return page


def rows_of(page: PreviewPage) -> list[tuple[str, str, str]]:
    return [(r.path, r.strength, r.triggers) for r in page.fields.lora_list.rows()]


def test_the_pair_chosen_goes_to_the_preview_with_its_strengths(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    preview = preview_page_of(window)
    preview.fields.prompt_edit.setPlainText("1girl")
    settle(preview)
    a, b, c = make_loras(tmp_path, 3)
    page = checked(
        window, BakeLoraRow(str(a)), BakeLoraRow(str(b), "0.7"), BakeLoraRow(str(c), "0.4")
    )
    index = [(p.a, p.b) for p in page.result.report.pairs].index((1, 2))  # type: ignore[union-attr]
    page.pair_combo.setCurrentIndex(index)

    page.preview_button.click()
    settle(preview)

    assert window.stack.currentWidget() is preview and preview.mode == IMAGE_MODE
    assert rows_of(preview) == [(str(b), "0.7", "bword"), (str(c), "0.4", "cword")]
    assert preview.fields.prompt_edit.toPlainText() == "1girl"
    assert preview.fields.handoff_label.isVisible()
    assert not window.worker.queue.snapshots()  # nothing was started


@pytest.mark.parametrize("mode", [GRID_MODE, BLOCKS_MODE, EXPLORE_MODE])
def test_the_preview_goes_to_the_image_mode(
    make_window: MakeWindow, tmp_path: Path, mode: str
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    preview = preview_page_of(window)
    preview.mode_bar.buttons[mode].click()
    settle(preview)
    a, b = make_loras(tmp_path)
    page = checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b)))

    page.preview_button.click()
    settle(preview)

    assert preview.mode == IMAGE_MODE


def test_block_weights_are_not_carried_and_the_note_goes_when_the_loras_change(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    preview = preview_page_of(window)
    a, b = make_loras(tmp_path)
    page = checked(window, BakeLoraRow(str(a), weights="global=0.5"), BakeLoraRow(str(b)))

    page.preview_button.click()
    settle(preview)

    label = preview.fields.handoff_label
    assert "block weights of a.safetensors" in label.text() and label.isVisible()
    assert preview.fields.lora_list.rows()[0].weights == ""
    preview.fields.prompt_edit.setPlainText("1boy")
    assert label.isVisible()  # the LoRAs are still those
    rows = preview.fields.lora_list.row_widgets()
    rows[0].strength_edit.setText("0.5")
    rows[0].down_button.click()
    preview.fields.lora_list.add_row()
    assert label.isVisible()  # the weights are still missing
    rows[0].picker.set_path(str(tmp_path / "other.safetensors"))
    assert not label.isVisible()


def test_a_second_hand_over_before_the_words_are_read_still_proposes_them(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    preview = preview_page_of(window)
    a, b = make_loras(tmp_path)
    page = checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b)))

    page.preview_button.click()
    page.preview_button.click()
    settle(preview)

    assert [row[2] for row in rows_of(preview)] == ["aword", "bword"]
    preview.fields.lora_list.row_widgets()[0].triggers_edit.setText("")
    page.preview_button.click()
    settle(preview)
    assert [row[2] for row in rows_of(preview)] == ["", "bword"]  # cleared by the user


def test_a_repeated_row_is_asked_about(make_window: MakeWindow, tmp_path: Path) -> None:
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    window = make_window(generate_child(tmp_path), confirm_replace=refuse)
    window.show()
    preview = preview_page_of(window)
    a, b = make_loras(tmp_path)
    preview.fields.lora_list.set_rows([BakeLoraRow(str(a), "0.3"), BakeLoraRow(str(a), "0.9")])
    settle(preview)
    page = checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b)))

    page.preview_button.click()

    assert "a.safetensors" in asked[0] and len(preview.fields.lora_list.rows()) == 2


def test_other_loras_are_asked_about_and_no_keeps_them(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    window = make_window(generate_child(tmp_path), confirm_replace=refuse)
    window.show()
    preview = preview_page_of(window)
    a, b, c = make_loras(tmp_path, 3)
    preview.fields.lora_list.set_rows([BakeLoraRow(str(c), "0.3", triggers="mine")])
    settle(preview)
    page = checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b)))

    page.preview_button.click()

    assert "c.safetensors" in asked[0]
    assert window.stack.currentWidget() is page
    assert page.preview_label.text() == "Nothing was changed: the Preview page keeps its LoRAs."
    assert page.preview_label.isVisible()
    assert rows_of(preview) == [(str(c), "0.3", "mine")]

    page.fields.lora_list.row_widgets()[0].strength_edit.setText("0.5")  # the result goes
    assert not page.preview_label.text()


def test_a_file_already_there_is_not_asked_about_and_keeps_its_words(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    window = make_window(generate_child(tmp_path), confirm_replace=refuse)
    window.show()
    preview = preview_page_of(window)
    a, b = make_loras(tmp_path)
    preview.fields.lora_list.set_rows([BakeLoraRow(str(a), triggers="mine")])
    settle(preview)
    page = checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b)))

    page.preview_button.click()
    settle(preview)

    assert asked == []
    assert rows_of(preview) == [(str(a), "", "mine"), (str(b), "", "bword")]


def test_the_handed_rows_are_remembered_without_new_words(
    make_window: MakeWindow, tmp_path: Path, store: QSettings
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    preview = preview_page_of(window)
    a, b = make_loras(tmp_path)
    page = checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b)))
    page.preview_button.click()
    settle(preview)
    preview.fields.lora_list.row_widgets()[0].triggers_edit.setText("")

    second = make_window(generate_child(tmp_path))
    again = preview_page_of(second)
    settle(again)

    assert rows_of(again) == [(str(a), "", ""), (str(b), "", "bword")]
    assert not again.fields.handoff_label.text()


def test_the_pair_makes_an_image_with_both_loras(make_window: MakeWindow, tmp_path: Path) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    preview = preview_page_of(window)
    a, b = make_loras(tmp_path)
    page = checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b), "0.7"))
    page.preview_button.click()
    preview.fields.checkpoint.set_path(str(make_checkpoint(tmp_path, "base.safetensors")))
    preview.fields.prompt_edit.setPlainText("1girl")
    settle(preview)

    preview.check_button.click()
    wait_job(preview)

    args = window.worker.queue.snapshots()[-1].args
    text = " ".join(args)
    assert str(a) in text and str(b) in text and "0.7" in text
    assert "--prompt=aword, bword, 1girl" in args


def test_the_button_shows_with_the_result_of_loras_only(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    page = compat_of(window)
    window.show_page("compatibility")
    assert not page.preview_button.isVisible()
    page.send_to_preview()  # no result: nothing happens
    assert window.stack.currentWidget() is page

    a, b = make_loras(tmp_path)
    checked(window, BakeLoraRow(str(a)), BakeLoraRow(str(b)))
    QApplication.processEvents()
    assert page.preview_button.isVisible()


# -- Fix conflict ---------------------------------------------------------------------------------


def test_a_finished_fix_goes_to_the_preview_with_its_reference(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    fake = FakeMerge()
    window = make_window(fake)
    window.show()
    preview = preview_page_of(window)
    preview.set_mode(GRID_MODE)
    page = compat_fix_page_of(window)
    pair = make_pair(tmp_path / "models")
    preview.fields.lora_list.set_rows([BakeLoraRow(str(pair[1]), triggers="typed")])
    settle(preview)
    fake.produce = pair[1]
    out = tmp_path / "fixed.safetensors"
    fill(page, *pair, out)
    page.start_button.click()
    wait_until(lambda: page.check_again_box.isVisible())

    page.preview_button.click()
    settle(preview)

    assert window.stack.currentWidget() is preview and preview.mode == IMAGE_MODE
    rows = preview.fields.lora_list.rows()
    assert [(r.path, r.strength) for r in rows] == [(str(pair[0]), ""), (str(out), "")]
    assert rows[1].triggers == "typed"  # the words of the LoRA before the fix
    assert "Fix conflict page" in preview.fields.handoff_label.text()


def test_a_refused_hand_over_of_a_fix_says_so(make_window: MakeWindow, tmp_path: Path) -> None:
    window = make_window(generate_child(tmp_path), confirm_replace=lambda _text: False)
    window.show()
    preview = preview_page_of(window)
    preview.fields.lora_list.set_rows([BakeLoraRow(str(tmp_path / "mine.safetensors"))])
    page = compat_fix_page_of(window)
    page.send_to_preview()  # nothing written: nothing happens
    assert page.check_again_label.text() == ""
    page._written = tmp_path / "new.safetensors"
    page._started = CompatFixForm(reference=str(tmp_path / "ref.safetensors"))

    page.send_to_preview()

    assert "the Preview page keeps its LoRAs" in page.check_again_label.text()
