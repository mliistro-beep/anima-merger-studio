"""The Preview page, Explore mode: the merge, the tries, the sheet and Save this merge."""

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QSettings
from pytestqt.qtbot import QtBot

from anima_merger.preview.explore_seeds import weight_seeds
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.merge_form import MergeForm, WeightsSource
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_explore_form import ExploreForm
from anima_merger.viewmodel.preview_grid_memory import EXPLORE_MODE
from tests.unit.bake_helpers import make_checkpoint

from .conftest import MakeWindow
from .grid_helpers import explore_child, explore_mode
from .preview_helpers import out_of, preview_page_of, settle, wait_job


def args_of(window: MainWindow) -> tuple[str, ...]:
    return window.worker.queue.snapshots()[-1].args


def two_models(tmp_path: Path) -> tuple[str, str]:
    folder = tmp_path / "models"
    folder.mkdir(exist_ok=True)
    return (
        str(make_checkpoint(folder, "a.safetensors")),
        str(make_checkpoint(folder, "b.safetensors")),
    )


def merge_page_of(window: MainWindow) -> MergePage:
    page = window._pages["merge"]
    assert isinstance(page, MergePage)
    return page


def test_explore_hides_the_checkpoint_and_needs_two_models(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(explore_child())
    window.show()
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")

    explore_mode(page)

    assert page.explore_fields.isVisible() and not page.fields.checkpoint.isVisible()
    assert not page.start_button.isEnabled()
    assert "Choose 2 or 3 checkpoints" in page.todo_label.text()
    assert "8 merges" in page.explore_fields.cells_label.text()


def test_check_gives_the_merge_and_no_model(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    models = two_models(tmp_path)
    window = make_window(explore_child())
    window.show()
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    explore_mode(page, models)

    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    merge = args.index("--merge")
    assert args[0] == "explore" and args[merge + 1 : merge + 3] == models
    assert not any(arg.startswith("--model") for arg in args)
    assert "could be made" in page.result_label.text()


def test_start_gets_an_explore_seed_and_saves_a_merge_on_the_merge_page(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    models = two_models(tmp_path)
    window = make_window(explore_child())
    window.show()
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    explore_mode(page, models)
    page.explore_fields.count_edit.setText("3")
    page.explore_fields.low_edit.setText("0.2")
    settle(page)

    page.start_button.click()
    wait_job(page)

    seed = page.explore_fields.seed_edit.text()
    assert seed and f"--explore-seed={seed}" in args_of(window)
    assert out_of(args_of(window)).name.startswith("explore_merge_a_")
    box = page.explore_result
    assert box.isVisible() and box.sheet_view.has_image() and box.choice_box.isVisible()
    expected = weight_seeds(int(seed), 3)
    assert [box.choice_combo.itemData(i) for i in range(box.choice_combo.count())] == list(expected)

    box.choice_combo.setCurrentIndex(1)
    box.save_button.click()

    merge = merge_page_of(window)
    assert window.stack.currentWidget() is merge
    form = merge.fields.current_form()
    assert (form.model_a, form.model_b) == models
    assert form.source is WeightsSource.RANDOM and form.seed == str(expected[1])
    assert (form.low, form.high) == ("0.2", "1")


def test_save_asks_before_replacing_the_models_of_the_merge_page(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    models = two_models(tmp_path)
    window = make_window(explore_child(), confirm_replace=lambda _text: False)
    window.show()
    merge_page_of(window).fields.pickers[0].set_path(str(tmp_path / "other.safetensors"))
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    explore_mode(page, models)
    page.explore_fields.count_edit.setText("2")
    settle(page)
    page.start_button.click()
    wait_job(page)

    page.explore_result.save_button.click()

    assert window.stack.currentWidget() is page
    assert "keeps its models" in page.explore_result.save_label.text()


def test_the_options_of_the_explore_mode_are_remembered(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    models = two_models(tmp_path)
    first = make_window(explore_child())
    page = preview_page_of(first)
    explore_mode(page, models)
    page.explore_fields.count_edit.setText("4")
    page.explore_fields.seed_edit.setText("77")
    settle(page)

    second = make_window(explore_child())
    again = preview_page_of(second)
    settle(again)

    assert again.mode == EXPLORE_MODE
    assert again.explore_fields.current_explore() == ExploreForm(
        models=models, count="4", explore_seed="77"
    )


def test_every_help_button_of_the_explore_mode_has_its_card(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(explore_child())
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    explore_mode(page)

    keys = {button._key for button in page.findChildren(HelpButton)}

    assert {"explore.merge", "explore.method", "explore.explore-seed", "explore.check"} <= keys
    assert all(button.view().found for button in page.findChildren(HelpButton))


def test_the_explore_mode_speaks_italian(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    from anima_merger.i18n import set_language

    set_language("it")
    models = two_models(tmp_path)
    window = make_window(explore_child())
    window.show()
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    explore_mode(page, models)

    assert page.mode_bar.buttons[EXPLORE_MODE].text() == "Esplora"
    page.check_button.click()
    wait_job(page)
    assert "Con queste scelte si può fare un'esplorazione" in page.result_label.text()


def answering(asked: list[str], *, yes: bool) -> Callable[[str], bool]:
    """A replace question that notes the words asked and gives `yes`."""

    def answer(text: str) -> bool:
        asked.append(text)
        return yes

    return answer


def finished_exploration(window: MainWindow, models: tuple[str, ...]) -> None:
    page = preview_page_of(window)
    page.fields.prompt_edit.setPlainText("1girl")
    explore_mode(page, models)
    page.explore_fields.count_edit.setText("2")
    settle(page)
    page.start_button.click()
    wait_job(page)


def test_save_asks_when_the_merge_page_has_the_same_models_in_other_roles(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    asked: list[str] = []
    a, b = two_models(tmp_path)
    window = make_window(explore_child(), confirm_replace=answering(asked, yes=True))
    window.show()
    merge = merge_page_of(window)
    merge.fields.pickers[0].set_path(b)
    merge.fields.pickers[1].set_path(a)
    finished_exploration(window, (a, b))

    preview_page_of(window).explore_result.save_button.click()

    assert len(asked) == 1 and "b.safetensors" in asked[0]
    form = merge.fields.current_form()
    assert (form.model_a, form.model_b) == (a, b)


def test_save_asks_when_the_merge_page_has_other_weights_for_the_same_models(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    asked: list[str] = []
    a, b = two_models(tmp_path)
    window = make_window(explore_child(), confirm_replace=answering(asked, yes=False))
    window.show()
    merge = merge_page_of(window)
    merge.fields.set_form(
        MergeForm(model_a=a, model_b=f"{tmp_path}/models/./b.safetensors", preset="flat")
    )
    finished_exploration(window, (a, b))

    preview_page_of(window).explore_result.save_button.click()

    assert len(asked) == 1 and "weights" in asked[0]
    assert merge.fields.current_form().source is not WeightsSource.RANDOM


def test_save_does_not_ask_when_the_merge_page_is_empty(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    asked: list[str] = []
    models = two_models(tmp_path)
    window = make_window(explore_child(), confirm_replace=answering(asked, yes=True))
    window.show()
    finished_exploration(window, models)

    preview_page_of(window).explore_result.save_button.click()

    assert asked == [] and window.stack.currentWidget() is merge_page_of(window)


def test_the_new_blocks_chosen_in_advanced_mode_are_remembered_after_simple_mode(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    first = make_window(explore_child())
    first.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(first)
    explore_mode(page)
    combo = page.explore_fields.new_blocks_combo
    combo.setCurrentIndex(combo.findData("from_source"))
    first.modes.set_mode(UiMode.SIMPLE)
    page.explore_fields.count_edit.setText("3")
    settle(page)
    assert page.explore_fields.current_explore().new_blocks == "keep_a"  # what a job uses

    second = make_window(explore_child())
    again = preview_page_of(second)
    settle(again)

    combo = again.explore_fields.new_blocks_combo
    assert combo.currentData() == "from_source"
