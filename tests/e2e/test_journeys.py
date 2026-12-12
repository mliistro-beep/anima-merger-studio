"""Journeys across pages in the real window (M4.10e3).

Each hand-over between two pages has its own test next to its page; here are the ones still
missing: the History loading a model into the page of each operation that writes one, and a
whole path through four pages, where every page must get the files of the one before:
Compatibility -> Fix conflict -> Start -> Check the pair again -> Compatibility again -> Use in
the Preview.
"""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QPushButton
from pytestqt.qtbot import QtBot

from anima_merger.history.journal import append_entry
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.viewmodel.compat_run import CompatResult
from anima_merger.viewmodel.preview_grid_memory import IMAGE_MODE
from tests.e2e.test_history_again import opened, page_of_key
from tests.e2e.test_history_page import journal, select_rows
from tests.unit.compat_cli_helpers import collide_in
from tests.unit.compat_helpers import factors_lora
from tests.unit.history_helpers import entry

from .compat_fix_helpers import compat_fix_page_of, settle
from .conftest import MakeWindow
from .helpers import wait_until
from .merge_helpers import FakeMerge
from .preview_helpers import preview_page_of
from .preview_helpers import settle as settle_preview

# -- the History loads a model into the page of its operation ----------------------------------
# The page's own reading of a recipe is stubbed: each page has its tests of Load recipe... (in
# its test_*_page.py); here only the way from the History to the right page is under test.


@pytest.mark.parametrize("command", ["bake", "lora-merge", "lora-resize", "extract", "compat-fix"])
def test_the_history_loads_a_model_into_the_page_of_its_operation(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, command: str
) -> None:
    model = tmp_path / "out.safetensors"
    model.write_bytes(b"x")
    written = entry(
        1, command=command, args=(command, "--out", str(model)), outputs=({"path": model},)
    )
    append_entry(journal(tmp_path), written)
    window, page = opened(make_window, qtbot)
    target = page_of_key(window, command)
    loaded: list[str] = []
    target.load_recipe = loaded.append
    select_rows(qtbot, page, 0)

    assert page.detail.load_button.isVisible()
    page.detail.load_button.click()

    assert loaded == [str(model)]
    assert window.stack.currentWidget() is target


# -- Compatibility -> Fix conflict -> Check again -> Preview ------------------------------------


def colliding(folder: Path) -> tuple[Path, Path]:
    folder.mkdir()
    fn_a, fn_b = collide_in(range(14, 19))
    return (
        factors_lora(folder, "a.safetensors", fn_a),
        factors_lora(folder, "b.safetensors", fn_b),
    )


def compat_of(window: MainWindow) -> CompatPage:
    page = window._pages["compatibility"]
    assert isinstance(page, CompatPage)
    return page


def run_compat(compat: CompatPage) -> None:
    wait_until(lambda: not compat.fields.is_reading())
    wait_until(lambda: not compat.is_checking_form())
    compat.run_button.click()
    wait_until(lambda: not compat.is_running())


def fix_suggestion(compat: CompatPage) -> QPushButton:
    (button,) = [b for b in compat.suggestion_buttons if b.text() == "Fix conflict"]
    return button


def test_a_conflict_is_fixed_checked_again_and_tried_in_the_preview(
    window: MainWindow, fake: FakeMerge, tmp_path: Path
) -> None:
    a, b = colliding(tmp_path / "models")
    out = tmp_path / "fixed.safetensors"
    fake.produce = b  # the fix "writes" a LoRA the checks can read
    compat = compat_of(window)
    window.show_page("compatibility")
    rows_shown = compat.fields.lora_list.row_widgets()
    assert len(rows_shown) >= 2
    for row, path in zip(rows_shown[:2], (a, b), strict=True):
        row.picker.set_path(str(path))
    run_compat(compat)
    assert isinstance(compat.result, CompatResult)

    # 1. Compatibility -> Fix conflict: the pair of the suggestion.
    fix_suggestion(compat).click()
    QApplication.processEvents()
    fix = compat_fix_page_of(window)
    assert window.stack.currentWidget() is fix
    form = fix.fields.current_form()
    assert {form.reference, form.fix} == {str(a), str(b)}

    # 2. Start: the fix is written where the page says.
    fix.fields.output.set_path(str(out))
    settle(fix)
    fix.start_button.click()
    wait_until(lambda: fix.check_again_box.isVisible())
    (call,) = fake.calls
    assert f"--out={out}" in call.args
    assert out.read_bytes() == b.read_bytes()  # the file the next pages read

    # 3. Check the pair again: Compatibility with the reference and the new LoRA.
    fix.check_again_button.click()
    QApplication.processEvents()
    assert window.stack.currentWidget() is compat
    rows = [row.path for row in compat.fields.current_form().loras]
    assert rows == [form.reference, str(out)]
    first_result = compat.result
    run_compat(compat)
    assert isinstance(compat.result, CompatResult) and compat.result is not first_result
    assert [row.path for row in compat.result.rows] == [form.reference, str(out)]

    # 4. Use in the Preview: the two LoRAs of the pair checked again.
    compat.preview_button.click()
    preview = preview_page_of(window)
    settle_preview(preview)
    assert window.stack.currentWidget() is preview
    assert preview.mode == IMAGE_MODE
    sent = [row.path for row in preview.fields.lora_list.rows()]
    assert sent == [form.reference, str(out)]

    # The Fix conflict page is as the fix left it: going on did not change it.
    window.show_page("compat-fix")
    after = fix.fields.current_form()
    assert (after.reference, after.fix, after.out) == (form.reference, form.fix, str(out))
    assert fix.check_again_box.isVisible()
