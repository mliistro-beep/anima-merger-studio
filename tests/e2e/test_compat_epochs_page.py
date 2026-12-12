"""The epochs mode of the Compatibility page in the real window: the mode switch, a folder and some
files of tiny epochs, the checks, a real comparison with its candidates and map, saving, help and
the Italian window."""

import json
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from anima_merger.i18n import set_language
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.help_card import HelpButton
from tests.unit.epochs_cli_helpers import growing_training

from .conftest import MakeWindow
from .helpers import wait_until


def page_of(window: MainWindow) -> CompatPage:
    window.show_page("compatibility")
    page = window.stack.currentWidget()
    assert isinstance(page, CompatPage)
    page.epochs_button.setChecked(True)
    QApplication.processEvents()
    return page


def result_of(page: CompatPage) -> object:
    """The result shown (a function, so a type checker does not keep an earlier narrowing)."""
    return page.result


def settle(page: CompatPage) -> None:
    wait_until(lambda: not page.epochs_fields.is_reading())
    wait_until(lambda: not page.is_checking_form())


def run(page: CompatPage) -> None:
    page.run_button.click()
    wait_until(lambda: not page.is_running())


@pytest.fixture
def page(window: MainWindow) -> CompatPage:
    return page_of(window)


@pytest.fixture
def training(tmp_path: Path) -> Path:
    folder = tmp_path / "run"
    growing_training(folder)
    return folder


def use_folder(page: CompatPage, folder: Path) -> None:
    page.epochs_fields.folder.set_path(str(folder))
    settle(page)


# -- the mode and the fields ------------------------------------------------------------------


def test_the_epochs_mode_shows_its_own_fields_and_keeps_the_loras(
    window: MainWindow, page: CompatPage
) -> None:
    fields = page.epochs_fields
    assert fields.isVisible() and not page.fields.isVisible()
    assert fields.folder.isVisible() and not fields.file_list.isVisible()
    assert page.run_button.text() == "Compare"
    assert not fields.weights_button.isVisible()  # advanced

    fields.files_button.setChecked(True)
    window.advanced_check.setChecked(True)

    assert fields.file_list.isVisible() and not fields.folder.isVisible()
    assert fields.weights_button.isVisible() and fields.source_combo.isVisible()
    page.loras_button.setChecked(True)
    assert page.fields.isVisible() and not fields.isVisible()
    assert page.run_button.text() == "Check"


def test_a_new_epochs_mode_asks_for_the_folder(page: CompatPage) -> None:
    settle(page)

    assert "Choose the folder that holds the epochs of the training." in page.todo_label.text()
    assert not page.run_button.isEnabled()


def test_a_folder_is_read_and_said(page: CompatPage, training: Path) -> None:
    use_folder(page, training)

    assert page.todo_label.text() == ""
    assert page.epochs_fields.look_label.text() == (
        "5 epochs of the training run, measured on 28 blocks."
    )
    assert page.run_button.isEnabled() and page.epochs_fields.weights_button.isEnabled()


def test_files_are_added_and_removed(
    page: CompatPage, training: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fields = page.epochs_fields
    fields.files_button.setChecked(True)
    paths = sorted(str(path) for path in training.iterdir())
    monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a, **k: (paths[:3], ""))

    fields.add_button.click()
    settle(page)

    assert fields.file_list.count() == 3 and fields.count_label.text() == "3 of 30 files"
    assert fields.look_label.text().startswith("3 epochs")
    fields.add_button.click()  # the same files again: not added twice
    assert fields.file_list.count() == 3
    fields.file_list.item(0).setSelected(True)
    fields.remove_button.click()
    fields.file_list.item(0).setSelected(True)
    fields.remove_button.click()
    settle(page)
    assert fields.file_list.count() == 1
    assert "Add the epoch files: 2 to 30 files of one training (1 now)." in page.todo_label.text()


def test_a_folder_of_two_trainings_and_a_strength_of_zero_are_refused(
    page: CompatPage, training: Path
) -> None:
    from tests.synthetic import write_lora

    write_lora(training / "other.safetensors", blocks=28, values="random", seed=9)
    use_folder(page, training)

    assert "The epochs cannot be compared: " in page.todo_label.text()
    assert not page.run_button.isEnabled()
    (training / "other.safetensors").unlink()
    page.epochs_fields.folder.set_path(str(training) + "/")
    page.epochs_fields.strength_edit.setText("0")
    settle(page)
    assert "A strength of 0 sets every epoch to zero" in page.todo_label.text()


def test_the_weights_editor_opens_for_the_generation_of_the_epochs(
    window: MainWindow, page: CompatPage, training: Path
) -> None:
    window.advanced_check.setChecked(True)
    use_folder(page, training)

    page.epochs_fields.weights_button.click()
    dialog = page.epochs_fields.weights_dialog
    assert dialog is not None
    dialog.editor.set_text("global=0.5")
    dialog.accept()
    settle(page)

    assert page.epochs_fields.current_form().weights == "global=0.5"
    assert page.epochs_fields.weights_label.text() == "global=0.5"


# -- a real comparison ----------------------------------------------------------------------


def test_a_training_is_compared_with_candidates_signs_and_map(
    page: CompatPage, training: Path
) -> None:
    use_folder(page, training)

    run(page)

    assert page.headline_label.text().startswith(
        "The comparison of 5 epochs is done, in the order of the epoch numbers the files record."
    )
    view = page.epochs_view
    assert view.isVisible() and view.candidates_label.text().startswith("1. [")
    assert "Strength to use for it in Krita or ComfyUI:" in view.candidates_label.text()
    assert view.signals_label.text().startswith("[")
    heatmap = view.heatmap_view.heatmap()
    assert heatmap is not None and len(heatmap.rows) == 5
    assert page.report_view.isVisible() and not page.maps_box.isVisible()
    assert not page.suggestions_box.isVisible()


def test_changing_mode_drops_the_result(page: CompatPage, training: Path) -> None:
    use_folder(page, training)
    run(page)
    assert result_of(page) is not None

    page.loras_button.setChecked(True)

    assert result_of(page) is None and not page.epochs_view.isVisible()


def test_the_comparison_is_saved_as_json_and_csv(
    page: CompatPage, training: Path, tmp_path: Path
) -> None:
    use_folder(page, training)
    run(page)

    page.save("json", str(tmp_path / "e.json"))
    wait_until(lambda: page.saves.saved_label.text().startswith("Saved: "))
    page.save("csv", str(tmp_path / "e.csv"))
    wait_until(lambda: "e.csv" in page.saves.saved_label.text())

    assert json.loads((tmp_path / "e.json").read_text(encoding="utf-8"))["schema_version"] == 1
    assert (tmp_path / "e.csv").is_file()


# -- help and language --------------------------------------------------------------------------


def test_every_field_has_a_help_button_with_a_card(
    window: MainWindow, page: CompatPage, training: Path
) -> None:
    window.advanced_check.setChecked(True)
    use_folder(page, training)
    run(page)

    keys = {button._key for button in page.findChildren(HelpButton)}

    assert {
        "compat.limit.modes",
        "compat.limit.epochs-files",
        "compat.epochs",
        "compat.limit.epochs-options",
        "compat.weights",
        "compat.source-blocks",
        "compat.base",
        "compat.limit.epochs-result",
        "compat.limit.epochs-map",
    } <= keys
    assert all(button.view().found for button in page.findChildren(HelpButton))


def test_the_epochs_mode_in_italian(make_window: MakeWindow, training: Path) -> None:
    set_language("it")
    window = make_window()
    window.show()
    page = page_of(window)
    use_folder(page, training)

    run(page)

    assert page.epochs_button.text() == "Epoche di una LoRA"
    assert page.epochs_fields.look_label.text().startswith("5 epoche dell'addestramento run")
    assert page.headline_label.text().startswith("Il confronto di 5 epoche è terminato")
    heatmap = page.epochs_view.heatmap_view.heatmap()
    assert heatmap is not None and heatmap.rows[0].part == "epoca 1"


def test_a_cancel_says_the_comparison_was_cancelled(
    page: CompatPage, training: Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    release = threading.Event()

    def slow(form: object, **options: object) -> object:
        release.wait(5)
        from anima_merger.core.jobs import Cancelled

        raise Cancelled

    monkeypatch.setattr("anima_merger.ui.compat_page.compare_epoch_files", slow)
    use_folder(page, training)
    page.run_button.click()

    page.cancel_button.click()
    release.set()

    assert page.headline_label.text() == "The comparison was cancelled. Nothing was written."


# -- what the review found ----------------------------------------------------------------------


def slow_comparison(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Make the comparison wait until the event is set, then say it was cancelled."""

    from anima_merger.core.jobs import Cancelled

    release = threading.Event()

    def slow(form: object, **options: object) -> object:
        release.wait(5)
        raise Cancelled

    monkeypatch.setattr("anima_merger.ui.compat_page.compare_epoch_files", slow)
    return release


def test_an_unexpected_error_of_the_look_is_said_in_plain_words(
    page: CompatPage, training: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(form: object) -> object:
        raise RuntimeError("internal detail")

    monkeypatch.setattr("anima_merger.ui.epochs_fields.look_at_epochs", broken)
    use_folder(page, training)

    text = page.todo_label.text()
    assert "The epochs cannot be compared: Something unexpected stopped" in text
    assert "internal detail" not in text and "being read" not in text
    assert not page.run_button.isEnabled()


def test_a_change_in_the_hidden_mode_does_not_stop_the_comparison(
    page: CompatPage, training: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = slow_comparison(monkeypatch)
    use_folder(page, training)
    page.run_button.click()

    page.fields.changed.emit()  # e.g. a LoRA of the other mode finished reading

    assert page.is_running()
    release.set()
    wait_until(lambda: not page.is_running())


def test_a_change_during_the_comparison_stops_it_and_nothing_old_is_saved(
    page: CompatPage, training: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = slow_comparison(monkeypatch)
    use_folder(page, training)
    page.run_button.click()

    page.epochs_fields.strength_edit.setText("0.5")
    page.save("json", str(tmp_path / "old.json"))

    assert not page.is_running() and result_of(page) is None
    assert page.headline_label.text() == "The comparison was cancelled. Nothing was written."
    assert not page.saves.isVisible()
    release.set()
    settle(page)
    assert not (tmp_path / "old.json").exists()


def test_weights_that_zero_every_block_are_refused_before_the_comparison(
    page: CompatPage, training: Path
) -> None:
    use_folder(page, training)

    page.epochs_fields.set_weights("global=0")
    settle(page)

    assert "These block weights set every block the epochs change to zero" in (
        page.todo_label.text()
    )
    assert not page.run_button.isEnabled()


def test_a_folder_fixed_on_disk_is_read_again_when_the_mode_comes_back(
    page: CompatPage, training: Path
) -> None:
    from tests.synthetic import write_lora

    write_lora(training / "other.safetensors", blocks=28, values="random", seed=9)
    use_folder(page, training)
    assert "The epochs cannot be compared: " in page.todo_label.text()
    (training / "other.safetensors").unlink()

    page.loras_button.setChecked(True)
    page.epochs_button.setChecked(True)
    settle(page)

    assert page.todo_label.text() == ""
    assert page.epochs_fields.look_label.text().startswith("5 epochs")


def test_a_failed_comparison_says_comparison(
    page: CompatPage, training: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.core.errors import AnimaMergerError

    def failing(form: object, **options: object) -> object:
        raise AnimaMergerError("the files changed while they were read")

    monkeypatch.setattr("anima_merger.ui.compat_page.compare_epoch_files", failing)
    use_folder(page, training)
    run(page)

    assert page.headline_label.text() == (
        "The comparison could not be done: The files changed while they were read"
    )
