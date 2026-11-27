"""The Preview page, Grid mode: the axes, Check, Start, the sheet, Resume and what is remembered."""

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, QUrl
from PySide6.QtWidgets import QFileDialog
from pytestqt.qtbot import QtBot

from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_grid_form import DEFAULT_RANDOM_SEEDS, GridAxisRow, GridForm
from anima_merger.viewmodel.preview_grid_memory import GRID_MODE, IMAGE_MODE
from anima_merger.viewmodel.preview_ready import Readiness
from tests.unit.bake_helpers import make_checkpoint

from .conftest import MakeWindow
from .grid_helpers import grid_child, grid_mode, seeds
from .helpers import wait_until
from .preview_helpers import fill, make_files, out_of, preview_page_of, settle, wait_job


def READY() -> Readiness:  # noqa: N802 - stands for the reading of the page
    return Readiness(runtime_missing=False, models_missing=())


def args_of(window: MainWindow) -> tuple[str, ...]:
    return window.worker.queue.snapshots()[-1].args


def test_the_mode_buttons_switch_to_grid_and_keep_the_form(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    assert page.fields.output.isVisible() and not page.grid_fields.isVisible()

    page.mode_bar.buttons[GRID_MODE].click()

    assert page.mode == GRID_MODE and page.grid_fields.isVisible()
    assert not page.fields.output.isVisible()  # a grid gets a folder, not an image file
    assert page.fields.prompt_edit.toPlainText() == "1girl"
    assert page.mode_bar.buttons["blocks"].isEnabled()
    assert page.mode_bar.buttons["explore"].isEnabled()
    assert "random weights" in page.mode_bar.buttons["explore"].toolTip()
    page.mode_bar.buttons[IMAGE_MODE].click()
    assert page.fields.output.isVisible() and not page.grid_fields.isVisible()


def test_grid_check_runs_grid_check_without_a_folder(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    grid_mode(page, seeds("1,2"))

    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    assert args[0] == "grid" and args[-1] == "--check" and "--x=seed=1,2" in args
    assert not any(arg.startswith("--out") for arg in args)
    assert "could be made" in page.result_label.text()
    assert not page.grid_result.isVisible()


def test_grid_start_makes_a_new_folder_and_shows_the_sheet(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    opened: list[QUrl] = []
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child(delay=0.1))
    window.show()
    page = preview_page_of(window)
    page._open_url = opened.append
    fill(page, checkpoint, "1girl")
    grid_mode(page, GridForm(GridAxisRow("seed", "1,2"), GridAxisRow("cfg", "4,6")))
    assert "4 images" in page.grid_fields.cells_label.text()

    page.start_button.click()
    assert "4 images" in page.result_label.text()
    wait_until(lambda: page.job_box.progress_bar.value() > 0)
    wait_job(page)

    folder = out_of(args_of(window))
    assert folder.name.startswith("grid_base_") and folder.parent.name == "generated"
    assert str(folder) in page.result_label.text()
    box = page.grid_result
    assert box.isVisible() and box.sheet_view.has_image() and not box.sheet_combo.isVisible()
    assert not box.resume_button.isVisible()
    box.open_sheet_button.click()
    box.open_folder_button.click()
    assert [url.toLocalFile() for url in opened] == [str(folder / "sheet.jpg"), str(folder)]


def test_a_z_axis_gives_one_sheet_per_value_chosen_in_a_list(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    form = GridForm(
        GridAxisRow("seed", "1,2"),
        GridAxisRow("cfg", "4,6"),
        GridAxisRow("sampler", "er_sde,euler"),
    )
    grid_mode(page, form)

    page.start_button.click()
    wait_job(page)

    box = page.grid_result
    assert [path.name for path in box.sheets()] == ["sheet_z01.jpg", "sheet_z02.jpg"]
    assert box.sheet_combo.isVisible()
    box.sheet_combo.setCurrentIndex(1)
    assert box.shown_sheet() == box.sheets()[1]


def test_a_grid_that_stopped_is_resumed_in_the_same_folder(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child(fail_once=True))
    window.show()
    page = preview_page_of(window)
    page._read = READY
    fill(page, checkpoint, "1girl")
    grid_mode(page, seeds("1,2,3"))
    page.start_button.click()
    wait_job(page)
    first = args_of(window)
    assert "Resume" in page.result_label.text()
    assert page.grid_result.resume_button.isVisible()

    page.grid_fields.axis_rows["x"].values_edit.setText("7,8")  # the form changed meanwhile
    settle(page)
    page.grid_result.resume_button.click()
    wait_job(page)

    assert args_of(window) == first  # the same grid, the same folder
    assert "ready" in page.result_label.text()
    assert page.grid_result.sheet_view.has_image()
    assert not page.grid_result.resume_button.isVisible()


def test_the_cell_count_follows_the_values_and_the_limit_blocks_start(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    many = ",".join(str(n) for n in range(1, 12))
    grid_mode(page, GridForm(GridAxisRow("seed", many), GridAxisRow("steps", many)))

    assert "121 images" in page.grid_fields.cells_label.text()
    assert not page.start_button.isEnabled()
    assert "the limit is 100" in page.todo_label.text()


def test_random_seeds_fill_the_values(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    grid_mode(page, seeds(""))
    row = page.grid_fields.axis_rows["x"]
    assert row.seeds_button.isVisible()

    row.seeds_button.click()

    assert len(set(row.values_edit.text().split(","))) == DEFAULT_RANDOM_SEEDS


def test_the_names_follow_the_loras_and_the_mode(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    grid_mode(page, seeds("1"))
    combo = page.grid_fields.axis_rows["y"].name_combo
    names = [combo.itemData(index) for index in range(combo.count())]
    assert "strength1" in names and "model" not in names

    window.modes.set_mode(UiMode.ADVANCED)
    names = [combo.itemData(index) for index in range(combo.count())]
    assert {"flow_shift", "model", "scale"} <= set(names)
    combo.setCurrentIndex(combo.findData("scale"))
    assert page.grid_fields.scale_box.isVisible()


def test_a_scale_axis_sends_its_blocks_and_its_lora(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])
    grid_mode(page, GridForm(GridAxisRow("scale", "0,1"), scale_blocks="12-15"))

    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    assert "--x=scale=0,1" in args and "--scale-blocks=12-15" in args
    assert "--scale-lora=1" in args


def test_the_checkpoints_of_a_model_axis_are_chosen_with_the_file_window(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    other = make_checkpoint(tmp_path / "models", "other.safetensors")
    chosen = [str(checkpoint), str(other)]
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: (chosen, ""))
    window = make_window(grid_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    grid_mode(page, GridForm(GridAxisRow("model")))
    row = page.grid_fields.axis_rows["x"]
    assert row.files.isVisible() and not row.values_edit.isVisible()

    row.files.add_button.click()
    settle(page)
    page.check_button.click()
    wait_job(page)

    assert f"--x=model={checkpoint},{other}" in args_of(window)


def test_a_wrong_axis_blocks_start_with_its_message(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "a red dress")

    grid_mode(page, GridForm(GridAxisRow("prompt", "blue,green")))

    assert not page.start_button.isEnabled()
    assert "is not in the prompt" in page.todo_label.text()


def test_the_axes_and_the_mode_are_remembered(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    first = make_window(grid_child())
    page = preview_page_of(first)
    grid_mode(page, GridForm(GridAxisRow("seed", "1,2"), GridAxisRow("cfg", "4,6")))

    second = make_window(grid_child())
    again = preview_page_of(second)
    settle(again)

    assert again.mode == GRID_MODE
    assert again.grid_fields.current_grid() == GridForm(
        GridAxisRow("seed", "1,2"), GridAxisRow("cfg", "4,6")
    )


def test_every_help_button_of_the_grid_mode_has_its_card(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(grid_child())
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    grid_mode(page, seeds("1"))

    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    assert {"grid.x", "grid.y", "grid.z", "grid.check", "grid.limit.cells"} <= keys
    assert all(button.view().found for button in buttons)


def test_the_grid_mode_speaks_italian(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    from anima_merger.i18n import set_language

    set_language("it")
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    grid_mode(page, seeds("1,2"))

    assert page.mode_bar.buttons[GRID_MODE].text() == "Griglia"
    assert "2 immagini nella griglia" in page.grid_fields.cells_label.text()
    page.check_button.click()
    wait_job(page)
    assert "Con queste scelte si può fare una griglia" in page.result_label.text()


def test_a_checkpoint_with_a_comma_in_its_path_is_refused(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    other = make_checkpoint(tmp_path / "models", "other, v2.safetensors")
    window = make_window(grid_child())
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")

    grid_mode(page, GridForm(GridAxisRow("model", models=(str(checkpoint), str(other)))))

    assert not page.start_button.isEnabled()
    assert "comma" in page.todo_label.text()


def test_a_check_after_a_grid_keeps_its_sheet_and_resume(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child(fail_once=True))
    window.show()
    page = preview_page_of(window)
    page._read = READY
    fill(page, checkpoint, "1girl")
    grid_mode(page, seeds("1,2"))
    page.start_button.click()
    wait_job(page)
    assert page.grid_result.resume_button.isVisible()

    page.check_button.click()
    wait_job(page)

    assert page.grid_result.isVisible() and page.grid_result.resume_button.isVisible()
    assert page.grid_result.resume_button.isEnabled()


def test_resume_is_off_while_the_runtime_is_missing(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child(fail_once=True))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    grid_mode(page, seeds("1,2"))
    page.start_button.click()
    wait_job(page)  # the reading after the job says the runtime is missing

    resume = page.grid_result.resume_button
    assert resume.isVisible() and not resume.isEnabled()
    assert "runtime" in resume.toolTip()
    page.resume_grid()
    assert len(window.worker.queue.snapshots()) == 1  # nothing queued


def test_a_grid_that_stops_before_its_folder_offers_no_resume(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child(fail_early=True))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    grid_mode(page, seeds("1,2"))

    page.start_button.click()
    wait_job(page)

    assert "Resume" not in page.result_label.text() and "Start" in page.result_label.text()
    assert not page.grid_result.resume_button.isVisible()


def test_changing_mode_clears_the_words_of_the_other_mode(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(grid_child())
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    grid_mode(page, seeds("1,2"))
    page.check_button.click()
    wait_job(page)
    assert page.result_label.text() and page.command_view.text()

    page.mode_bar.buttons[IMAGE_MODE].click()

    assert page.result_label.text() == "" and page.command_view.text() == ""
    assert not page.details_view.isVisible()
