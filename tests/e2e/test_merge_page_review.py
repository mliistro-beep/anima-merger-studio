"""The Merge page after the review: stale block counts, hidden options, bounds, the written
file, the debounced check off the window's thread, the recipe and its sources."""

import shutil
import threading
import time
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from anima_merger.core.inspect import inspect_file
from anima_merger.core.precision import Precision
from anima_merger.ui import main_window as main_window_module
from anima_merger.ui import merge_page as merge_page_module
from anima_merger.ui.background_call import wait_for_calls
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.widgets import model_picker as picker_module
from anima_merger.viewmodel.merge_form import WeightsSource
from anima_merger.viewmodel.merge_recipe import load_recipe, recipe_report
from anima_merger.viewmodel.merge_result import written_path
from anima_merger.viewmodel.merge_validation import validate_form
from tests.unit.merge_helpers import merge

from .helpers import close_and_delete, wait_until
from .merge_helpers import FakeMerge, fill, settle, tiny

# -- P1: a count that belongs to the file that was there before is never used --------------------


def hold_reads(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Header reads wait for the returned event."""
    release = threading.Event()
    real = inspect_file

    def slow(given: str | Path) -> object:
        release.wait(10)
        return real(given)

    monkeypatch.setattr(picker_module, "inspect_file", slow)
    return release


def test_a_path_changed_to_a_larger_file_keeps_start_off_until_its_read_ends(
    page: MergePage,
    models: tuple[Path, Path, Path],
    out: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    big = tiny(models[2], "big.safetensors", blocks=40)
    fill(page, models[0], models[1], out)
    assert page.start_button.isEnabled()
    release = hold_reads(monkeypatch)
    try:
        page.fields.pickers[0].set_path(str(big))

        assert page.fields.pickers[0].block_count() is None
        assert not page.start_button.isEnabled() and not page.check_button.isEnabled()
        wait_until(lambda: not page.is_checking_form())  # the form check has run
        assert not page.start_button.isEnabled()
        assert "cannot be used yet" in page.todo_label.text()
    finally:
        release.set()
    settle(page)
    assert page.fields.pickers[0].block_count() == 40
    assert page.start_button.isEnabled()


def test_typing_in_a_model_field_turns_start_off_at_once(
    page: MergePage, models: tuple[Path, Path, Path], out: Path
) -> None:
    fill(page, models[0], models[1], out)
    assert page.start_button.isEnabled()

    page.fields.pickers[1].picker.edit.setText(str(models[2] / "b.safetensors") + "x")

    assert page.fields.pickers[1].block_count() is None
    assert not page.start_button.isEnabled()  # before editing finishes, before any check


# -- P2: what Simple mode hides but still uses --------------------------------------------------


def test_a_recipe_loaded_in_simple_mode_lists_the_hidden_options_it_sets(
    page: MergePage, models: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    _, real = merge(
        made, [models[0], models[1]], glob=0.25, precision=Precision.BF16, hash_sources=False
    )

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    note = page.fields.hidden_note
    assert note.isVisible()
    for words in ("global=0.25", "output precision bf16", "no hashes", "Advanced mode"):
        assert words in note.text()
    form = page.fields.current_form()  # nothing was reset
    assert form.precision == "bf16" and form.no_hash and form.weights_text == "global=0.25"


def test_the_note_follows_the_hidden_values_and_goes_in_advanced_mode(
    window: MainWindow, page: MergePage
) -> None:
    fields = page.fields
    assert fields.hidden_note.isHidden()
    window.advanced_check.setChecked(True)
    fields.precision_combo.setCurrentIndex(fields.precision_combo.findData("fp16"))
    assert fields.hidden_note.isHidden()  # shown in Advanced mode: nothing is hidden there

    window.advanced_check.setChecked(False)

    assert fields.hidden_note.isVisible() and "precision fp16" in fields.hidden_note.text()
    assert fields.current_form().precision == "fp16"


# -- P3: the bounds ----------------------------------------------------------------------------


def test_the_bounds_are_off_with_a_reason_until_a_preset_is_chosen(
    window: MainWindow, page: MergePage
) -> None:
    fields = page.fields

    assert fields.high_edit.isVisible() and not fields.high_edit.isEnabled()
    assert fields.bounds_note.isVisible() and "Choose a preset" in fields.bounds_note.text()
    assert "Choose a preset" in fields.high_edit.toolTip()
    fields.preset_combo.setCurrentIndex(fields.preset_combo.findData("ramp_up"))
    assert fields.high_edit.isEnabled() and fields.bounds_note.isHidden()
    window.advanced_check.setChecked(True)
    assert fields.low_edit.isVisible() and fields.low_edit.isEnabled()


def test_a_flat_preset_switches_only_the_lower_value_off(
    window: MainWindow, page: MergePage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields

    fields.preset_combo.setCurrentIndex(fields.preset_combo.findData("flat"))

    assert fields.low_edit.isVisible() and not fields.low_edit.isEnabled()
    assert fields.high_edit.isEnabled()
    assert "lower value is not used" in fields.bounds_note.text()
    window.advanced_check.setChecked(False)
    assert fields.bounds_note.isHidden()  # the lower value is not shown in Simple mode
    assert fields.high_edit.isVisible() and fields.high_edit.isEnabled()


def test_typed_weights_have_no_bounds_at_all(window: MainWindow, page: MergePage) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields

    fields.source_combo.setCurrentIndex(fields.source_combo.findData(WeightsSource.MANUAL.value))

    assert not fields.low_edit.isVisible() and not fields.high_edit.isVisible()


# -- P4: the file that was written --------------------------------------------------------------


def test_the_written_file_is_the_output_submitted_not_the_line_of_the_command(
    page: MergePage,
    fake: FakeMerge,
    models: tuple[Path, Path, Path],
    out: Path,
    tmp_path: Path,
) -> None:
    fake.merge_lines = [f"Written: {tmp_path / 'somewhere-else.safetensors'} (1 B)"]
    fill(page, models[0], models[1], out)

    page.start_button.click()
    page.fields.output.set_path(str(tmp_path / "changed-after.safetensors"))  # the form moves on
    wait_until(lambda: "File written" in page.result_label.text())

    assert str(out) in page.result_label.text()
    assert page._written == out and page.show_recipe_button.isVisible()


def test_a_finished_merge_without_its_file_shows_no_recipe(
    page: MergePage,
    fake: FakeMerge,
    models: tuple[Path, Path, Path],
    out: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake.merge_lines = [f"Written: {out} (1 B)"]
    monkeypatch.setattr(FakeMerge, "_write", lambda self, spec: None)  # nothing is made
    fill(page, models[0], models[1], out)

    page.start_button.click()
    wait_until(lambda: "finished" in page.result_label.text())

    assert not out.exists() and not page.show_recipe_button.isVisible()
    assert written_path(["Written: x (1 B)"]) is not None  # the line alone would have said yes


# -- P5: the check of the form waits, and runs off the window's thread ---------------------------


def count_validations(monkeypatch: pytest.MonkeyPatch) -> list[threading.Thread]:
    threads: list[threading.Thread] = []

    def counting(form: object, counts: object) -> object:
        threads.append(threading.current_thread())
        return validate_form(form, counts)  # type: ignore[arg-type]

    monkeypatch.setattr(merge_page_module, "validate_form", counting)
    return threads


def test_typing_asks_for_one_check_that_runs_off_the_window_thread(
    page: MergePage, monkeypatch: pytest.MonkeyPatch
) -> None:
    settle(page)
    threads = count_validations(monkeypatch)

    for text in ("1", "12", "123", "1234"):  # keys typed one after the other
        page.fields.seed_edit.setText(text)
    assert not page.start_button.isEnabled()
    settle(page)

    assert len(threads) == 1
    assert threads[0] is not threading.main_thread()


def test_an_answer_for_a_form_that_changed_meanwhile_is_dropped(
    page: MergePage,
    models: tuple[Path, Path, Path],
    out: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill(page, models[0], models[1], out)
    entered = threading.Event()
    release = threading.Event()

    def held(form: object, counts: object) -> object:
        entered.set()
        release.wait(10)
        return validate_form(form, counts)  # type: ignore[arg-type]

    monkeypatch.setattr(merge_page_module, "validate_form", held)
    try:
        page.fields.output.set_path(str(out.parent / "first.safetensors"))
        wait_until(entered.is_set)  # the check of the first form is in flight
        page.fields.output.set_path("")  # and the form moves on: no output now
        monkeypatch.setattr(merge_page_module, "validate_form", validate_form)
    finally:
        release.set()
    settle(page)

    assert "Choose where" in page.todo_label.text()  # the answer of the newer form
    assert not page.start_button.isEnabled()


def test_a_check_that_raises_is_told_not_lost(
    page: MergePage, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(form: object, counts: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(merge_page_module, "validate_form", broken)

    page.fields.seed_edit.setText("5")
    wait_until(lambda: "could not be checked" in page.todo_label.text())

    assert not page.start_button.isEnabled()
    assert "boom" not in page.todo_label.text()


# -- P6: closing does not wait for ever ---------------------------------------------------------


def test_closing_the_window_waits_only_a_little_for_a_stuck_call(
    window: MainWindow,
    page: MergePage,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    monkeypatch.setattr(main_window_module, "_CALLS_WAIT_MS", 100)
    monkeypatch.setattr(merge_page_module, "load_recipe", lambda path, folders: release.wait(10))
    page.load_recipe(str(tmp_path / "x.safetensors"))
    try:
        started = time.monotonic()
        assert window.close()
        assert time.monotonic() - started < 3
        assert not wait_for_calls(10)  # the call is still there; closing did not wait for it
    finally:
        release.set()
    assert wait_for_calls(5000)
    QApplication.processEvents()


# -- P14: the form while a recipe is read -----------------------------------------------------


def test_the_form_is_off_while_a_recipe_is_read(
    page: MergePage,
    models: tuple[Path, Path, Path],
    out: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fill(page, models[0], models[1], out)
    release = threading.Event()
    real = load_recipe

    def slow(path: str, folders: object) -> object:
        release.wait(10)
        return real(path, folders)  # type: ignore[arg-type]

    monkeypatch.setattr(merge_page_module, "load_recipe", slow)
    made = tmp_path / "made"
    made.mkdir()
    _, recipe_file = merge(made, [models[0], models[1]], glob=0.25)
    try:
        page.load_recipe(str(recipe_file))

        assert not page.fields.isEnabled() and not page.load_button.isEnabled()
        assert not page.start_button.isEnabled()
        assert "recipe is being read" in page.start_button.toolTip()
    finally:
        release.set()
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    assert page.fields.isEnabled() and page.load_button.isEnabled()


def test_show_recipe_is_off_while_its_read_runs(
    page: MergePage,
    fake: FakeMerge,
    models: tuple[Path, Path, Path],
    out: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    _, real_file = merge(made, [models[0], models[1]], glob=0.25)
    fake.produce = real_file
    fill(page, models[0], models[1], out)
    page.start_button.click()
    wait_until(lambda: page.show_recipe_button.isVisible())
    release = threading.Event()
    real = recipe_report

    def slow(path: str) -> str:
        release.wait(10)
        return real(path)

    monkeypatch.setattr(merge_page_module, "recipe_report", slow)
    try:
        page.show_recipe_button.click()
        assert not page.show_recipe_button.isEnabled()
    finally:
        release.set()
    wait_until(lambda: page.recipe_dialog is not None)

    assert page.show_recipe_button.isEnabled()
    assert page.recipe_dialog is not None
    close_and_delete(page.recipe_dialog)
    wait_until(lambda: page.recipe_dialog is None)

    page.show_recipe_button.click()  # the window opens again after it was closed
    wait_until(lambda: page.recipe_dialog is not None)
    assert page.recipe_dialog.isVisible()
    close_and_delete(page.recipe_dialog)


# -- S1 and P9: the sources a recipe names -----------------------------------------------------


@pytest.fixture
def made_recipe(models: tuple[Path, Path, Path], tmp_path: Path) -> Path:
    made = tmp_path / "made"
    made.mkdir()
    _, recipe_file = merge(made, [models[0], models[1]], glob=0.25)
    return recipe_file


def test_a_source_with_the_name_but_not_the_content_is_warned_next_to_its_field(
    page: MergePage,
    models: tuple[Path, Path, Path],
    made_recipe: Path,
    tmp_path: Path,
) -> None:
    mine = tmp_path / "mine"
    mine.mkdir()
    tiny(mine, "a.safetensors", seed=99)  # the name of A, other values
    shutil.copy(models[1], mine / "b.safetensors")  # B is the same file
    page.fields.pickers[0].set_path(str(mine / "a.safetensors"))
    page.fields.pickers[1].set_path(str(mine / "b.safetensors"))
    page.fields.output.set_path(str(tmp_path / "result.safetensors"))
    settle(page)

    page.load_recipe(str(made_recipe))
    wait_until(lambda: "same name, different file" in page.recipe_label.text())
    settle(page)

    first, second = page.fields.pickers[0], page.fields.pickers[1]
    assert first.path() == str(mine / "a.safetensors")  # the folder of the chosen models wins
    assert first.warning_label.isVisible() and "different file" in first.warning_label.text()
    assert second.warning_label.isHidden()
    assert page.start_button.isEnabled()  # a warning, not a block
    first.set_path(str(models[0]))  # another file: the warning goes with the old one
    assert first.warning_label.isHidden()


def test_a_source_with_another_block_count_than_the_recipe_is_warned_in_the_message(
    page: MergePage,
    models: tuple[Path, Path, Path],
    made_recipe: Path,
    tmp_path: Path,
) -> None:
    mine = tmp_path / "mine"
    mine.mkdir()
    tiny(mine, "a.safetensors", blocks=40)  # the name of A, 40 blocks instead of 28
    page.fields.pickers[0].set_path(str(mine / "a.safetensors"))
    settle(page)

    page.load_recipe(str(made_recipe))
    wait_until(lambda: "has 40 blocks but the recipe read 28" in page.recipe_label.text())

    assert "may not mean the same" in page.recipe_label.text()
    page.fields.pickers[0].set_path("")  # the field leaves that file: its note goes
    wait_until(lambda: "has 40 blocks" not in page.recipe_label.text())


def test_the_recipe_seed_is_said_not_to_count_without_random_weights(
    page: MergePage, models: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    _, real = merge(made, [models[0], models[1]], glob=0.25, seed=4)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    assert "not used unless you choose random weights" in page.recipe_label.text()


def test_a_hash_that_cannot_be_computed_is_said(
    page: MergePage,
    made_recipe: Path,
    models: tuple[Path, Path, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unreadable(path: Path) -> str:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(merge_page_module, "sha256_of_file", unreadable)
    page.fields.pickers[0].set_path(str(models[0]))
    settle(page)

    page.load_recipe(str(made_recipe))
    wait_until(lambda: "could not be computed" in page.recipe_label.text())

    assert "not proved to be the same file" in page.recipe_label.text()


def test_the_page_leaves_no_call_running(qtbot: QtBot) -> None:
    assert wait_for_calls(5000)
