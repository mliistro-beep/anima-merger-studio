"""The Merge page sends its merge to the Preview page as a temporary merge."""

from pathlib import Path

from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot

from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.merge_page import MergePage
from anima_merger.viewmodel.merge_form import MergeForm
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_grid_form import GridAxisRow, GridForm
from anima_merger.viewmodel.preview_grid_memory import BLOCKS_MODE, EXPLORE_MODE, IMAGE_MODE
from tests.unit.bake_helpers import make_checkpoint

from .conftest import MakeWindow
from .grid_helpers import blocks_mode, explore_child, explore_mode, grid_child, grid_mode
from .helpers import wait_until
from .preview_helpers import generate_child, make_files, preview_page_of, settle, wait_job


def args_of(window: MainWindow) -> tuple[str, ...]:
    return window.worker.queue.snapshots()[-1].args


def merge_page_of(window: MainWindow) -> MergePage:
    page = window._pages["merge"]
    assert isinstance(page, MergePage)
    return page


def fill_merge(window: MainWindow, tmp_path: Path, **values: str) -> tuple[str, str]:
    folder = tmp_path / "models"
    folder.mkdir(exist_ok=True)
    a = str(make_checkpoint(folder, "a.safetensors"))
    b = str(make_checkpoint(folder, "b.safetensors"))
    merge = merge_page_of(window)
    window.show_page("merge")
    merge.fields.set_form(MergeForm(model_a=a, model_b=b, **values))  # type: ignore[arg-type]
    wait_until(lambda: not any(picker.is_reading() for picker in merge.fields.pickers))
    return a, b


def test_try_in_the_preview_makes_images_from_the_merge_until_use_a_checkpoint(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "base")
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    page.fields.checkpoint.set_path(str(checkpoint))
    page.fields.prompt_edit.setPlainText("1girl")
    a, b = fill_merge(window, tmp_path, preset="ramp_up")

    merge_page_of(window).preview_button.click()

    assert window.stack.currentWidget() is page
    assert page.fields.merge_label.isVisible() and not page.fields.checkpoint.isVisible()
    assert "a.safetensors + b.safetensors" in page.fields.merge_label.text()
    settle(page)
    page.check_button.click()
    wait_job(page)
    args = args_of(window)
    merge = args.index("--merge")
    assert args[merge + 1 : merge + 3] == (a, b) and "--preset=ramp_up" in args
    assert not any(arg.startswith("--model") for arg in args)

    page.fields.use_checkpoint_button.click()
    settle(page)
    assert page.fields.checkpoint.isVisible() and not page.fields.merge_label.isVisible()
    page.check_button.click()
    wait_job(page)
    assert f"--model={checkpoint}" in args_of(window)


def test_a_merge_page_with_a_problem_says_what_to_fix_and_stays(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    merge = merge_page_of(window)
    fill_merge(window, tmp_path)  # a blend without weights

    merge.preview_button.click()

    assert window.stack.currentWidget() is merge
    assert merge.preview_label.isVisible() and merge.preview_label.text()

    fill_merge(window, tmp_path, preset="flat")  # the form changed: the message is old

    assert not merge.preview_label.isVisible() and not merge.preview_label.text()


def test_the_blocks_mode_goes_to_image_and_refuses_a_merge(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    blocks_mode(page)
    fill_merge(window, tmp_path, preset="flat")

    merge_page_of(window).preview_button.click()
    settle(page)

    assert page.mode == IMAGE_MODE
    page.mode_bar.buttons[BLOCKS_MODE].click()
    settle(page)
    assert not page.start_button.isEnabled()
    assert "one checkpoint" in page.todo_label.text()


def test_a_grid_of_a_merge_offers_the_axes_of_the_merge(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(grid_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    fill_merge(window, tmp_path, preset="flat")
    merge_page_of(window).preview_button.click()
    grid_mode(page, GridForm(GridAxisRow("method", "weighted_sum,slerp")))
    combo = page.grid_fields.axis_rows["y"].name_combo
    names = [combo.itemData(index) for index in range(combo.count())]
    assert {"weight", "method", "preset"} <= set(names) and "model" not in names

    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    assert args[0] == "grid" and "--x=method=weighted_sum,slerp" in args and "--merge" in args


def test_the_temporary_merge_is_not_remembered(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    first = make_window(generate_child(tmp_path))
    fill_merge(first, tmp_path, preset="flat")
    merge_page_of(first).preview_button.click()
    assert preview_page_of(first).fields.current_form().merge is not None

    second = make_window(generate_child(tmp_path))
    again = preview_page_of(second)
    settle(again)

    assert again.fields.current_form().merge is None
    assert again.fields.checkpoint.isVisible() or not second.isVisible()


def test_the_explore_mode_goes_to_image_and_keeps_its_own_models(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(explore_child())
    window.show()
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    own = tuple(str(make_checkpoint(tmp_path, name)) for name in ("x.safetensors", "y.safetensors"))
    explore_mode(page, own)
    fill_merge(window, tmp_path, preset="flat")

    merge_page_of(window).preview_button.click()
    settle(page)

    assert page.mode == IMAGE_MODE
    page.mode_bar.buttons[EXPLORE_MODE].click()
    settle(page)
    assert page.start_button.isEnabled()
    page.check_button.click()
    wait_job(page)
    args = args_of(window)
    merge = args.index("--merge")
    assert args[0] == "explore" and args[merge + 1 : merge + 3] == own
    assert "--preset=flat" not in args


def test_the_precision_and_the_output_file_do_not_stop_a_preview(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    a, b = fill_merge(window, tmp_path, preset="flat")
    form = MergeForm(model_a=a, model_b=b, preset="flat", precision="bogus", out="x.txt")

    assert window.try_in_preview(form, (28, 28)) == ""
    merge = preview_page_of(window).fields.current_form().merge
    assert merge is not None and merge.block_count == 28


def test_another_problem_of_the_merge_page_stops_a_preview(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    a, b = fill_merge(window, tmp_path, preset="flat")
    form = MergeForm(model_a=a, model_b=b, preset="flat")

    text = window.try_in_preview(form, (28, 40))  # the larger model is not A

    assert "Fix the Merge page first" in text and "largest model first" in text
    assert preview_page_of(window).fields.current_form().merge is None


def test_a_weight_axis_says_that_the_weights_of_the_merge_page_are_not_used(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(grid_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    fill_merge(window, tmp_path, preset="flat")
    merge_page_of(window).preview_button.click()
    grid_mode(page, GridForm(GridAxisRow("weight", "0.3,0.5")))
    settle(page)

    assert page.start_button.isEnabled()
    assert "not used" in page.grid_fields.merge_note_label.text()
    assert page.grid_fields.merge_note_label.isVisible()
    page.check_button.click()
    wait_job(page)
    args = args_of(window)
    assert "--x=weight=0.3,0.5" in args and "--preset=flat" not in args

    page.fields.use_checkpoint_button.click()
    settle(page)
    assert not page.grid_fields.merge_note_label.isVisible()
    assert not page.start_button.isEnabled()
