"""The Merge page in the real window: modes, validation, check, start, recipe, help."""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog
from pytestqt.qtbot import QtBot

from anima_merger.core.source_limits import MAX_RANDOM_SEED
from anima_merger.jobs.spec import equivalent_command
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.merge_page import MergePage
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.merge_form import WeightsSource
from anima_merger.viewmodel.modes import UiMode
from tests.unit.merge_helpers import merge

from .helpers import wait_until
from .merge_helpers import FakeMerge, fill, settle, tiny

# -- modes -------------------------------------------------------------------------------------


def test_simple_mode_shows_only_the_basics(window: MainWindow, page: MergePage) -> None:
    fields = page.fields

    assert window.modes.mode() is UiMode.SIMPLE
    assert fields.method_combo.isVisible() and fields.preset_combo.isVisible()
    assert fields.output.isVisible() and fields.high_edit.isVisible()
    for hidden in (
        fields.source_combo,
        fields.weights,
        fields.seed_edit,
        fields.low_edit,
        fields.precision_combo,
        fields.new_blocks_combo,
        fields.keep_prefix_check,
        fields.no_hash_check,
    ):
        assert hidden.isHidden() or not hidden.isVisible()
    assert [fields.method_combo.itemData(i) for i in range(fields.method_combo.count())] == [
        "weighted_sum",
        "model_stock",
        "cosine_a",
    ]
    assert fields.method_combo.itemText(0).startswith("Blend")


def test_advanced_mode_shows_everything_that_applies(window: MainWindow, page: MergePage) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields

    assert fields.source_combo.isVisible() and fields.precision_combo.isVisible()
    assert fields.new_blocks_combo.isVisible() and fields.no_hash_check.isVisible()
    assert fields.method_combo.count() == 6
    assert fields.preset_combo.isVisible() and not fields.weights.isVisible()
    fields.source_combo.setCurrentIndex(fields.source_combo.findData(WeightsSource.MANUAL.value))
    assert fields.weights.isVisible() and not fields.preset_combo.isVisible()
    fields.source_combo.setCurrentIndex(fields.source_combo.findData(WeightsSource.RANDOM.value))
    assert fields.seed_edit.isVisible() and fields.low_edit.isVisible()


def test_switching_mode_keeps_what_was_typed_and_the_chosen_method(
    window: MainWindow, page: MergePage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    fields.method_combo.setCurrentIndex(fields.method_combo.findData("slerp"))
    fields.seed_edit.setText("12")
    fields.precision_combo.setCurrentIndex(fields.precision_combo.findData("bf16"))

    window.advanced_check.setChecked(False)

    assert fields.current_form().method == "slerp"  # kept, listed beside the simple ones
    assert fields.method_combo.count() == 4
    window.advanced_check.setChecked(True)
    assert fields.seed_edit.text() == "12" and fields.current_form().precision == "bf16"


def test_a_weights_text_is_noted_in_simple_mode_with_a_way_back(
    window: MainWindow, page: MergePage
) -> None:
    fields = page.fields
    window.advanced_check.setChecked(True)
    fields.source_combo.setCurrentIndex(fields.source_combo.findData(WeightsSource.MANUAL.value))
    fields.weights.set_text("global=0.3")

    window.advanced_check.setChecked(False)

    assert fields.hidden_note.isVisible() and "global=0.3" in fields.hidden_note.text()
    assert fields.use_preset_button.isVisible()
    fields.use_preset_button.click()
    assert fields.current_form().source is WeightsSource.PRESET
    assert fields.hidden_note.isHidden() or not fields.hidden_note.isVisible()


def test_the_third_model_follows_the_method(window: MainWindow, page: MergePage) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    third = fields.pickers[2]

    assert not third.isVisible()
    fields.method_combo.setCurrentIndex(fields.method_combo.findData("add_difference"))
    assert third.isVisible()
    assert fields._labels["model-0"].text() == "Model A"
    fields.method_combo.setCurrentIndex(fields.method_combo.findData("model_stock"))
    assert fields._labels["model-0"].text() == "Model A (anchor)"
    assert fields._labels["model-2"].text() == "Model C (other)"
    assert "automatic" in fields.method_words_label.text().lower() or "Averages" in (
        fields.method_words_label.text()
    )
    assert "da verificare su Anima" in fields.method_words_label.text()


def test_a_hidden_third_model_is_not_in_the_form(window: MainWindow, page: MergePage) -> None:
    page.fields.pickers[2].picker.set_path("/some/c.safetensors")

    assert page.fields.current_form().model_c == ""


# -- validation --------------------------------------------------------------------------------


def test_a_new_page_says_what_is_missing_and_cannot_run(page: MergePage) -> None:
    settle(page)
    text = page.todo_label.text()

    assert "Choose model A" in text and "Choose model B" in text and "Choose where" in text
    assert "needs weights" in text
    assert not page.check_button.isEnabled() and not page.start_button.isEnabled()
    assert page.start_button.toolTip()


def test_a_good_form_can_run(page: MergePage, models: tuple[Path, Path, Path], out: Path) -> None:
    fill(page, models[0], models[1], out)

    assert page.todo_label.text() == ""
    assert page.check_button.isEnabled() and page.start_button.isEnabled()


def test_a_smaller_model_first_is_explained(
    page: MergePage, models: tuple[Path, Path, Path], out: Path
) -> None:
    big = tiny(models[2], "big.safetensors", blocks=40)

    fill(page, models[0], big, out)

    assert "Put the largest model first" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    fill(page, big, models[0], out)
    assert page.todo_label.text() == ""


def test_an_existing_output_is_refused_before_running(
    page: MergePage, models: tuple[Path, Path, Path], out: Path
) -> None:
    out.write_bytes(b"x")

    fill(page, models[0], models[1], out)

    assert "already exists" in page.todo_label.text()
    assert "never overwritten" in page.todo_label.text()
    assert not page.start_button.isEnabled()


def test_a_bad_seed_and_a_bad_bound_are_told(
    window: MainWindow, page: MergePage, models: tuple[Path, Path, Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, models[0], models[1], out)
    fields = page.fields
    fields.source_combo.setCurrentIndex(fields.source_combo.findData(WeightsSource.RANDOM.value))

    fields.seed_edit.setText(str(MAX_RANDOM_SEED + 1))
    settle(page)
    assert "whole number" in page.todo_label.text()
    fields.seed_edit.setText("5")
    fields.low_edit.setText("0,5")
    settle(page)
    assert "point" in page.todo_label.text()
    fields.low_edit.setText("0.1")
    settle(page)
    assert page.todo_label.text() == ""


# -- check and start ----------------------------------------------------------------------------


def test_check_runs_merge_check_and_shows_its_text(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.check_lines = ["Merge: weighted_sum", "Disk space: ok", "Check passed: 0 errors."]
    fill(page, models[0], models[1], out)
    expected = (
        "merge",
        "--method=weighted_sum",
        f"--out={out}",
        "--preset=flat",
        "--high=0.5",
        "--check",
        "--",
        str(models[0]),
        str(models[1]),
    )

    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())

    assert [call.args for call in fake.calls] == [expected]
    assert (
        page.check_view.toPlainText()
        == "Merge: weighted_sum\nDisk space: ok\nCheck passed: 0 errors."
    )
    assert not out.exists()
    assert page.check_button.isEnabled()
    assert page.command_view.text() == ""


def test_a_check_that_finds_errors_says_so(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.check_lines = ["error: the destination is a link"]
    fake.exit_code = 1
    fill(page, models[0], models[1], out)

    page.check_button.click()
    wait_until(lambda: "found errors" in page.check_headline_label.text())

    assert "destination is a link" in page.check_view.toPlainText()
    assert "failed (exit code 1)" in page.check_view.toPlainText()


def test_start_queues_the_same_arguments_and_shows_the_command(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.merge_lines = ["Merge: weighted_sum", f"Written: {out} (1.0 MB)"]
    fill(page, models[0], models[1], out)
    expected = (
        "merge",
        "--method=weighted_sum",
        f"--out={out}",
        "--preset=flat",
        "--high=0.5",
        "--",
        str(models[0]),
        str(models[1]),
    )

    page.start_button.click()
    assert page.command_view.text() == equivalent_command(expected)
    wait_until(lambda: "File written" in page.result_label.text())

    assert [call.args for call in fake.calls] == [expected]
    assert str(out) in page.result_label.text()
    assert page.show_recipe_button.isVisible() and page.command_view.copy_button.isEnabled()
    page.command_view.copy_button.click()
    assert QApplication.clipboard().text() == page.command_view.text()


def test_the_queue_page_shows_the_job_of_the_merge(
    window: MainWindow, page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fill(page, models[0], models[1], out)

    page.start_button.click()
    wait_until(lambda: page.start_button.isEnabled())

    assert [job.label for job in window.worker.queue.snapshots()] == [
        "Merge into result.safetensors"
    ]


def test_the_buttons_wait_while_a_job_of_the_page_runs(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.gate.clear()
    fill(page, models[0], models[1], out)
    try:
        page.start_button.click()
        assert not page.start_button.isEnabled() and not page.check_button.isEnabled()
        assert "still running" in page.start_button.toolTip()
    finally:
        fake.gate.set()
    wait_until(lambda: page.start_button.isEnabled())


def test_a_failed_merge_says_what_to_do(
    page: MergePage, fake: FakeMerge, models: tuple[Path, Path, Path], out: Path
) -> None:
    fake.exit_code = 1
    fill(page, models[0], models[1], out)

    page.start_button.click()
    wait_until(lambda: "failed" in page.result_label.text())

    assert "Queue page" in page.result_label.text()
    assert not page.show_recipe_button.isVisible()


def test_a_closed_worker_is_told_in_words(
    window: MainWindow, page: MergePage, models: tuple[Path, Path, Path], out: Path
) -> None:
    fill(page, models[0], models[1], out)
    window.worker.shutdown()

    page.start_button.click()

    assert "closing" in page.result_label.text()


def test_the_recipe_of_the_written_file_can_be_shown(
    window: MainWindow,
    page: MergePage,
    fake: FakeMerge,
    models: tuple[Path, Path, Path],
    out: Path,
    qtbot: QtBot,
    tmp_path: Path,
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    _, real = merge(made, [models[0], models[1]], glob=0.25)
    fake.produce = real
    fill(page, models[0], models[1], out)
    page.start_button.click()
    wait_until(lambda: page.show_recipe_button.isVisible())

    page.show_recipe_button.click()
    wait_until(lambda: page.recipe_dialog is not None)

    dialog = page.recipe_dialog
    assert isinstance(dialog, RecipeDialog)
    assert dialog.view.text().startswith("Recipe of ") and "global=0.25" in dialog.view.text()
    dialog.close()


# -- recipe load --------------------------------------------------------------------------------


def test_a_recipe_fills_the_form(
    window: MainWindow,
    page: MergePage,
    models: tuple[Path, Path, Path],
    tmp_path: Path,
) -> None:
    _, real = merge(models[2], [models[0], models[1]], glob=0.25, seed=4, name="m.safetensors")
    window.advanced_check.setChecked(True)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    form = page.fields.current_form()
    assert (form.model_a, form.model_b) == (str(models[0]), str(models[1]))
    assert form.method == "weighted_sum" and form.source is WeightsSource.MANUAL
    assert form.weights_text == "global=0.25" and form.seed == "4"
    assert page.fields.weights.text() == "global=0.25" and page.fields.weights.isVisible()
    assert "seed 4" in page.recipe_label.text()
    assert form.out == ""  # the output is the user's to choose


def test_a_recipe_in_simple_mode_is_noted_not_lost(
    page: MergePage, models: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    _, real = merge(made, [models[0], models[1]], glob=0.25)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    assert page.fields.hidden_note.isVisible()
    assert "global=0.25" in page.fields.hidden_note.text()


def test_a_recipe_of_a_40_block_model_is_read_for_40_blocks(
    window: MainWindow, page: MergePage, tmp_path: Path
) -> None:
    folder = tmp_path / "m"
    folder.mkdir()
    a = tiny(folder, "a.safetensors", blocks=40)
    b = tiny(folder, "b.safetensors", blocks=28, seed=2)
    weights_text = "blocks.35=0.5"
    from anima_merger.core.arch import GENERATIONS, build_profile
    from anima_merger.core.weights_text import format_weights, parse_weights

    weights = parse_weights(build_profile(GENERATIONS[40]), weights_text)
    _, real = merge(folder, [a, b], weights=weights, name="o.safetensors")

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    assert page.fields.weights.text() == format_weights(weights)
    assert len(page.fields.weights.spins) == 40 + 4


def test_a_file_without_a_recipe_is_told_in_plain_words(
    page: MergePage, models: tuple[Path, Path, Path]
) -> None:
    page.load_recipe(str(models[0]))
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    assert "Anima Merger Studio" in page.recipe_label.text()
    assert page.load_button.isEnabled()
    (row,) = page.finding_list.rows()  # the card of the group explains it
    assert row.card_key == "errors.error.recipe"


def test_the_error_of_a_recipe_goes_when_another_recipe_is_loaded(
    page: MergePage, models: tuple[Path, Path, Path]
) -> None:
    page.load_recipe(str(models[0]))
    wait_until(lambda: bool(page.finding_list.rows()))
    _, real = merge(models[2], [models[0], models[1]], glob=0.25, seed=4, name="m.safetensors")

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    assert page.finding_list.rows() == ()


def test_a_recipe_whose_sources_are_gone_is_told_which(page: MergePage, tmp_path: Path) -> None:
    folder = tmp_path / "gone"
    folder.mkdir()
    a, b = tiny(folder, "a.safetensors"), tiny(folder, "b.safetensors", seed=2)
    _, real = merge(folder, [a, b], name="o.safetensors")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    real = real.rename(elsewhere / "o.safetensors")

    page.load_recipe(str(real))
    wait_until(lambda: "Not found" in page.recipe_label.text())

    assert "a.safetensors" in page.recipe_label.text()
    assert page.fields.current_form().model_a == ""


def test_an_unexpected_failure_while_loading_is_not_a_crash(
    page: MergePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str, folders: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.merge_page.load_recipe", broken)

    page.load_recipe(str(tmp_path / "x.safetensors"))
    wait_until(lambda: "unexpected" in page.recipe_label.text())

    assert "boom" not in page.recipe_label.text()


def test_the_load_button_asks_for_a_file(
    page: MergePage, monkeypatch: pytest.MonkeyPatch, models: tuple[Path, Path, Path]
) -> None:
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *args, **kwargs: (str(models[0]), "")
    )

    page.load_button.click()
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    page.recipe_label.setText("kept")
    page.load_button.click()
    assert page.recipe_label.text() == "kept"


def test_a_failed_recipe_report_is_told(
    page: MergePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.merge_page.recipe_report", broken)
    page._written = tmp_path / "x.safetensors"

    page.show_recipe_button.setVisible(True)
    page._show_recipe()
    wait_until(lambda: "unexpected" in page.result_label.text())
    page._written = None
    page._show_recipe()  # nothing written: nothing happens


# -- output and help ---------------------------------------------------------------------------


def test_the_output_dialog_never_asks_to_replace(
    page: MergePage, monkeypatch: pytest.MonkeyPatch, out: Path
) -> None:
    seen: dict[str, object] = {}

    def save(*args: object, **kwargs: object) -> tuple[str, str]:
        seen.update(kwargs)
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)

    page.fields.output.browse_button.click()

    assert page.fields.output.path() == str(out)
    assert seen["options"] == QFileDialog.Option.DontConfirmOverwrite


def test_a_name_without_an_ending_gets_safetensors(
    page: MergePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    chosen = tmp_path / "mix_v1.5"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(chosen), ""))

    page.fields.output.browse_button.click()

    assert page.fields.output.path() == f"{chosen}.safetensors"


def test_every_option_has_a_help_button_with_a_card(window: MainWindow, page: MergePage) -> None:
    window.advanced_check.setChecked(True)
    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    assert {
        "merge.models",
        "merge.limit.largest-first",
        "merge.method",
        "merge.weights",
        "merge.preset",
        "merge.random-seed",
        "merge.low",
        "merge.high",
        "merge.precision",
        "merge.keep-prefix",
        "merge.new-blocks",
        "merge.no-hash",
        "merge.out",
        "merge.check",
    } <= keys
    assert all(button.view().found for button in buttons)
