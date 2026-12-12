"""The Bake page in the real window: modes, validation, rows, check, start, recipe, help."""

import threading
from pathlib import Path

import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QFileDialog
from shiboken6 import isValid as valid

from anima_merger.core.arch import GENERATIONS, build_profile
from anima_merger.core.source_limits import MAX_BAKE_LORAS
from anima_merger.core.weights_text import parse_weights
from anima_merger.jobs.events import FindingEvent
from anima_merger.jobs.spec import equivalent_command
from anima_merger.ui.background_call import wait_for_calls
from anima_merger.ui.bake_page import BakePage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.bake_form import BakeLoraRow
from tests.unit.bake_helpers import bake, entry, make_checkpoint, make_lora
from tests.unit.merge_helpers import ckpt, merge

from .bake_helpers import bake_page_of, fill, make_files, rows_of, settle
from .helpers import wait_until
from .merge_helpers import FakeMerge


@pytest.fixture
def page(window: MainWindow) -> BakePage:
    return bake_page_of(window)


@pytest.fixture
def files(tmp_path: Path) -> tuple[Path, list[Path]]:
    return make_files(tmp_path / "models")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "baked.safetensors"


# -- modes -------------------------------------------------------------------------------------


def test_simple_mode_shows_the_basics_and_the_strength_only(
    window: MainWindow, page: BakePage
) -> None:
    fields, row = page.fields, rows_of(page)[0]

    assert fields.checkpoint.isVisible() and row.picker.isVisible()
    assert row.strength_edit.isVisible() and fields.output.isVisible()
    for hidden in (
        row.weights_button,
        row.source_combo,
        fields.precision_combo,
        fields.keep_prefix_check,
        fields.no_hash_check,
        fields.te_dir,
    ):
        assert not hidden.isVisible()


def test_advanced_mode_shows_everything_and_a_new_row_follows_the_mode(
    window: MainWindow, page: BakePage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    fields.lora_list.add_row()
    QApplication.processEvents()  # Qt shows a widget added to a visible layout a moment later

    for row in rows_of(page):
        assert row.weights_button.isVisible() and row.source_combo.isVisible()
    assert fields.precision_combo.isVisible() and fields.te_dir.isVisible()
    window.advanced_check.setChecked(False)
    assert not any(row.weights_button.isVisible() for row in rows_of(page))
    assert all(row.strength_edit.isVisible() for row in rows_of(page))


def test_hidden_values_are_noted_in_simple_mode_and_kept(
    window: MainWindow, page: BakePage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    fields.precision_combo.setCurrentIndex(fields.precision_combo.findData("bf16"))
    rows_of(page)[0].source_combo.setCurrentIndex(2)

    window.advanced_check.setChecked(False)

    assert fields.hidden_note.isVisible()
    assert "precision bf16" in fields.hidden_note.text()
    assert "generation of LoRA 1: 40 blocks" in fields.hidden_note.text()
    window.advanced_check.setChecked(True)
    assert fields.current_form().precision == "bf16" and not fields.hidden_note.isVisible()


# -- validation --------------------------------------------------------------------------------


def test_a_new_page_says_what_is_missing_and_cannot_run(page: BakePage) -> None:
    settle(page)
    text = page.todo_label.text()

    assert "Choose the checkpoint" in text and "Choose the file of LoRA 1" in text
    assert "Choose where" in text
    assert not page.check_button.isEnabled() and not page.start_button.isEnabled()
    assert page.start_button.toolTip()


def test_a_good_form_can_run(page: BakePage, files: tuple[Path, list[Path]], out: Path) -> None:
    fill(page, files[0], files[1], out)

    assert page.todo_label.text() == ""
    assert page.check_button.isEnabled() and page.start_button.isEnabled()


def test_a_checkpoint_that_is_a_lora_and_a_lora_that_is_a_checkpoint_are_told(
    page: BakePage, files: tuple[Path, list[Path]], out: Path
) -> None:
    fill(page, files[1][0], [files[0]], out)

    text = page.todo_label.text()
    assert text.count("cannot be used yet") == 2
    assert "needs a checkpoint" in page.fields.checkpoint.summary_label.text()
    assert not page.start_button.isEnabled()


def test_a_lora_for_more_blocks_than_the_checkpoint_is_refused(
    page: BakePage, files: tuple[Path, list[Path]], out: Path, tmp_path: Path
) -> None:
    big = make_lora(files[0].parent, "big.safetensors", blocks=40)

    fill(page, files[0], [big], out)

    assert "at least 40 blocks but the checkpoint has 28" in page.todo_label.text()
    rows_of(page)[0].source_combo.setCurrentIndex(1)  # made for 28: less than the file holds
    settle(page)
    assert "Choose 40 or more, or Automatic" in page.todo_label.text()
    rows_of(page)[0].source_combo.setCurrentIndex(0)  # Automatic: still too large for 28
    settle(page)
    assert "at least 40 blocks but the checkpoint has 28" in page.todo_label.text()


def test_a_bad_strength_a_missing_te_folder_and_an_existing_output_are_told(
    window: MainWindow, page: BakePage, files: tuple[Path, list[Path]], out: Path, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, files[0], files[1], out)
    rows_of(page)[0].strength_edit.setText("0,5")
    page.fields.te_dir.set_path(str(tmp_path / "nope"))
    out.write_bytes(b"x")
    settle(page)

    text = page.todo_label.text()
    assert "strength of LoRA 1" in text and "written with a point" in text
    assert "not an existing folder" in text and "already exists" in text
    assert not page.start_button.isEnabled()
    rows_of(page)[0].strength_edit.setText("-1e-05")
    page.fields.te_dir.set_path("")
    out.unlink()
    settle(page)
    assert page.todo_label.text() == ""


def test_weights_that_do_not_fit_the_checkpoint_are_told(
    page: BakePage, files: tuple[Path, list[Path]], out: Path
) -> None:
    fill(page, files[0], files[1], out)
    row = page.fields.lora_list
    row.set_rows([BakeLoraRow(str(files[1][0]), weights="blocks.30=0.5")])
    settle(page)

    assert "LoRA 1, weights:" in page.todo_label.text()


def test_the_same_lora_twice_is_a_note_not_a_problem(
    page: BakePage, files: tuple[Path, list[Path]], out: Path
) -> None:
    fill(page, files[0], [files[1][0], files[1][0]], out)

    assert page.todo_label.text() == "" and page.start_button.isEnabled()
    assert page.fields.duplicate_label.isVisible()
    assert "LoRA 1 and LoRA 2 are the same file" in page.fields.duplicate_label.text()
    rows_of(page)[1].picker.set_path(str(files[1][1]))
    assert not page.fields.duplicate_label.isVisible()


# -- rows --------------------------------------------------------------------------------------


def test_rows_are_added_numbered_moved_and_removed(
    page: BakePage, files: tuple[Path, list[Path]]
) -> None:
    lora_list = page.fields.lora_list
    seen: list[int] = []
    lora_list.changed.connect(lambda: seen.append(1))
    lora_list.add_row(BakeLoraRow(str(files[1][0]), strength="0.5"))
    lora_list.add_row(BakeLoraRow(str(files[1][1])))
    first, second, third = rows_of(page)

    assert [r.title_label.text() for r in rows_of(page)] == ["LoRA 1", "LoRA 2", "LoRA 3"]
    assert not first.up_button.isEnabled() and not third.down_button.isEnabled()
    third.up_button.click()
    assert rows_of(page) == [first, third, second]
    assert [r.title_label.text() for r in rows_of(page)] == ["LoRA 1", "LoRA 2", "LoRA 3"]
    assert [r.path for r in lora_list.rows()] == ["", str(files[1][1]), str(files[1][0])]
    first.down_button.click()
    assert rows_of(page)[1] is first
    first.down_button.click()
    first.down_button.click()  # at the end: nothing happens
    assert rows_of(page)[2] is first
    third.remove_button.click()
    assert len(rows_of(page)) == 2 and seen
    lora_list._move(first, 1)  # a move past the end, and a row that is gone, change nothing
    lora_list._remove(third)
    assert len(rows_of(page)) == 2


def test_the_list_stops_at_the_limit_and_says_why(page: BakePage) -> None:
    lora_list = page.fields.lora_list

    for _ in range(MAX_BAKE_LORAS - 1):
        assert lora_list.add_row()

    assert len(rows_of(page)) == MAX_BAKE_LORAS
    assert not lora_list.add_button.isEnabled()
    assert "at most 25" in lora_list.add_button.toolTip()
    assert not lora_list.add_row()
    rows_of(page)[-1].remove_button.click()
    assert lora_list.add_button.isEnabled()
    lora_list.set_rows([BakeLoraRow()] * (MAX_BAKE_LORAS + 3))
    assert len(rows_of(page)) == MAX_BAKE_LORAS


def test_the_weights_button_waits_for_the_checkpoint_and_edits_one_row(
    window: MainWindow, page: BakePage, files: tuple[Path, list[Path]], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    row = rows_of(page)[0]
    assert not row.weights_button.isEnabled() and "checkpoint first" in row.weights_button.toolTip()
    row.open_weights()
    assert row.weights_dialog is None
    fill(page, files[0], files[1], out)
    row = rows_of(page)[0]  # fill makes the rows again
    assert row.weights_button.isEnabled()

    row.weights_button.click()
    dialog = row.weights_dialog
    assert dialog is not None and len(dialog.editor.spins) == 28 + 4
    dialog.editor.set_text("global=0.5")
    dialog.accept()
    settle(page)

    assert page.fields.current_form().loras[0].weights == "global=0.5"
    assert row.weights_label.text() == "global=0.5"
    row.weights_button.click()
    assert row.weights_dialog is not None and row.weights_dialog.editor.text() == "global=0.5"
    row.weights_dialog.editor.set_text("global=0.1")
    row.weights_dialog.reject()
    assert rows_of(page)[0].row().weights == "global=0.5"
    row.weights_button.click()
    assert row.weights_dialog is not None
    row.weights_dialog.editor.set_text("global=1")
    row.weights_dialog.accept()
    assert row.row().weights == "" and row.weights_label.text() == "every block fully"


# -- check and start ----------------------------------------------------------------------------


def expected(
    files: tuple[Path, list[Path]], out: Path, *middle: str, check: bool = False
) -> tuple[str, ...]:
    return (
        "bake",
        f"--out={out}",
        f"--lora={files[1][0]}",
        *middle,
        *(("--check",) if check else ()),
        "--",
        str(files[0]),
    )


ROUNDED = FindingEvent(
    level="warning", code="bake_rounding_loss", reliability="probable", message="rounded"
)


def test_check_runs_bake_check_and_shows_its_text(
    page: BakePage, fake: FakeMerge, files: tuple[Path, list[Path]], out: Path
) -> None:
    fake.check_lines = ["Bake: 1 LoRA", "Check passed: 0 errors."]
    fake.findings = [ROUNDED]
    fill(page, files[0], files[1][:1], out)

    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())

    assert [call.args for call in fake.calls] == [expected(files, out, check=True)]
    assert page.check_view.toPlainText() == "Bake: 1 LoRA\nCheck passed: 0 errors."
    assert not out.exists() and page.check_button.isEnabled()
    (row,) = page.finding_list.rows()  # the list of the shared operation page
    assert row.card_key == "checks.warning.bake-rounding-loss"


def test_a_check_that_finds_errors_says_so(
    page: BakePage, fake: FakeMerge, files: tuple[Path, list[Path]], out: Path
) -> None:
    fake.check_lines = ["error: not enough free disk space"]
    fake.exit_code = 1
    fill(page, files[0], files[1][:1], out)

    page.check_button.click()
    wait_until(lambda: "bake would not start" in page.check_headline_label.text())

    assert "free disk space" in page.check_view.toPlainText()


def test_start_queues_the_same_arguments_and_shows_the_command(
    page: BakePage, fake: FakeMerge, files: tuple[Path, list[Path]], out: Path
) -> None:
    fill(page, files[0], files[1][:1], out)
    rows_of(page)[0].strength_edit.setText("0.8")
    settle(page)
    args = expected(files, out, "--strength=0.8")
    fake.merge_lines = [f"Written: {out} (1.0 MB)", "Text encoder part saved: /t/a-te.safetensors"]

    page.start_button.click()
    assert page.command_view.text() == equivalent_command(args)
    wait_until(lambda: "File written" in page.result_label.text())

    assert [call.args for call in fake.calls] == [args]
    assert str(out) in page.result_label.text()
    assert "1 text encoder file was written" in page.result_label.text()
    assert page.show_recipe_button.isVisible()
    page.command_view.copy_button.click()
    assert QApplication.clipboard().text() == page.command_view.text()


def test_advanced_options_two_loras_and_their_order_reach_the_command(
    window: MainWindow,
    page: BakePage,
    fake: FakeMerge,
    files: tuple[Path, list[Path]],
    out: Path,
    tmp_path: Path,
) -> None:
    window.advanced_check.setChecked(True)
    te = tmp_path / "te"
    te.mkdir()
    fill(page, files[0], files[1], out)
    first, second = rows_of(page)
    first.strength_edit.setText("-0.5")
    second.source_combo.setCurrentIndex(1)
    second.strength_edit.setText("1e-05")
    second.weights_button.click()
    assert second.weights_dialog is not None
    second.weights_dialog.editor.set_text("global=0.5, blocks.0-3=0.25")
    second.weights_dialog.accept()
    fields = page.fields
    fields.precision_combo.setCurrentIndex(fields.precision_combo.findData("fp16"))
    fields.keep_prefix_check.setChecked(True)
    fields.no_hash_check.setChecked(True)
    fields.te_dir.set_path(str(te))
    settle(page)

    page.start_button.click()
    wait_until(lambda: bool(fake.calls))

    assert fake.calls[0].args == (
        "bake",
        f"--out={out}",
        f"--lora={files[1][0]}",
        "--strength=-0.5",
        f"--lora={files[1][1]}",
        "--strength=1e-05",
        "--weights=global=0.5, blocks.0-3=0.25",
        "--source-blocks=28",
        "--precision=fp16",
        "--keep-prefix",
        "--no-hash",
        f"--te-dir={te}",
        "--",
        str(files[0]),
    )
    wait_until(lambda: page.start_button.isEnabled())
    second.up_button.click()
    settle(page)
    assert page.fields.current_form().loras[0].path == str(files[1][1])


def test_the_queue_shows_the_job_and_the_buttons_wait_while_it_runs(
    window: MainWindow, page: BakePage, fake: FakeMerge, files: tuple[Path, list[Path]], out: Path
) -> None:
    fake.gate.clear()
    fill(page, files[0], files[1][:1], out)
    try:
        page.start_button.click()
        assert not page.start_button.isEnabled() and not page.check_button.isEnabled()
        assert "still running" in page.start_button.toolTip()
    finally:
        fake.gate.set()
    wait_until(lambda: page.start_button.isEnabled())

    assert [job.label for job in window.worker.queue.snapshots()] == ["Bake into baked.safetensors"]


def test_a_failed_bake_says_what_to_do_and_a_closed_worker_is_told(
    window: MainWindow, page: BakePage, fake: FakeMerge, files: tuple[Path, list[Path]], out: Path
) -> None:
    fake.exit_code = 1
    fill(page, files[0], files[1][:1], out)

    page.start_button.click()
    wait_until(lambda: "failed" in page.result_label.text())

    assert "Queue page" in page.result_label.text() and not page.show_recipe_button.isVisible()
    window.worker.shutdown()
    page.start_button.click()
    assert "closing" in page.result_label.text()


def test_the_recipe_of_the_written_file_can_be_shown(
    page: BakePage, fake: FakeMerge, files: tuple[Path, list[Path]], out: Path, tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    real = bake(made, files[0], [entry(files[0], files[1][0], 0.5)])[1]
    fake.produce = real
    fill(page, files[0], files[1][:1], out)
    page.start_button.click()
    wait_until(lambda: page.show_recipe_button.isVisible())

    page.show_recipe_button.click()
    wait_until(lambda: page.recipe_dialog is not None)

    dialog = page.recipe_dialog
    assert isinstance(dialog, RecipeDialog)
    assert "Operation: bake" in dialog.view.text() and "strength 0.5" in dialog.view.text()
    dialog.close()


def test_a_failed_recipe_report_is_told(
    page: BakePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.bake_page.recipe_report", broken)
    page._written = tmp_path / "x.safetensors"
    page._show_recipe()
    wait_until(lambda: "unexpected" in page.result_label.text())
    page._written = None
    page._show_recipe()  # nothing written: nothing happens


# -- recipe load --------------------------------------------------------------------------------


def baked_from(files: tuple[Path, list[Path]], folder: Path, **options: object) -> Path:
    folder.mkdir(exist_ok=True)
    weights = parse_weights(build_profile(GENERATIONS[28]), "global=0.5")
    entries = [entry(files[0], files[1][0], 0.8, weights, 28), entry(files[0], files[1][1], -0.5)]
    return bake(folder, files[0], entries, **options)[1]  # type: ignore[arg-type]


def test_a_recipe_fills_the_form_in_advanced_mode(
    window: MainWindow, page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    real = baked_from(files, tmp_path / "made", precision=None)
    window.advanced_check.setChecked(True)
    page.fields.output.set_path("/kept/out.safetensors")

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    form = page.fields.current_form()
    assert form.checkpoint == "" and [r.path for r in form.loras] == ["", ""]  # not beside it
    assert [(r.strength, r.weights, r.source_blocks) for r in form.loras] == [
        ("0.8", "global=0.5", "28"),
        ("-0.5", "", ""),
    ]
    assert form.out == "/kept/out.safetensors"
    assert "Not found" in page.recipe_label.text()
    assert rows_of(page)[0].weights_label.text() == "global=0.5"
    assert rows_of(page)[0].source_combo.currentData() == "28"


def test_the_files_beside_the_recipe_are_found_and_the_hash_difference_is_told(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    folder = files[0].parent
    real = baked_from(files, tmp_path / "made")
    other = tmp_path / "other"
    other.mkdir()
    make_checkpoint(other, "base.safetensors", seed=9)  # same name and layout, other content
    page.fields.checkpoint.set_path(str(other / "base.safetensors"))
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    wait_until(lambda: "different hash" in page.fields.checkpoint.warning_label.text())
    settle(page)

    assert page.fields.checkpoint.path() == str(other / "base.safetensors")
    assert [r.path for r in page.fields.current_form().loras] == ["", ""]
    assert "same name, different file" in page.recipe_label.text()
    page.fields.checkpoint.set_path(str(folder / "base.safetensors"))  # the note goes away
    settle(page)
    assert "different hash" not in page.recipe_label.text()


def test_files_found_with_the_right_hash_load_without_a_warning(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    real = baked_from(files, tmp_path / "made")
    page.fields.checkpoint.set_path(str(files[0]))
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)
    wait_until(lambda: [r.picker.path() for r in rows_of(page)] == [str(p) for p in files[1]])

    assert [r.path for r in page.fields.current_form().loras] == [str(p) for p in files[1]]
    assert not page.fields.checkpoint.warning_label.isVisible()


def test_a_checkpoint_with_another_block_count_than_the_recipe_is_told(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    real = baked_from(files, tmp_path / "made")
    other = tmp_path / "other"
    other.mkdir()
    make_checkpoint(other, "base.safetensors", blocks=40)
    page.fields.checkpoint.set_path(str(other / "base.safetensors"))
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    wait_until(lambda: "has 40 blocks but the recipe read 28" in page.recipe_label.text())


def test_a_recipe_in_simple_mode_is_noted_not_lost(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    real = baked_from(files, tmp_path / "made")

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    assert page.fields.hidden_note.isVisible()
    assert "block weights of LoRA 1 (global=0.5)" in page.fields.hidden_note.text()


def test_other_files_are_told_in_plain_words(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    folder = tmp_path / "m2"
    folder.mkdir()
    _, merged = merge(
        folder, [ckpt(folder, "a.safetensors"), ckpt(folder, "b.safetensors", seed=2)]
    )

    page.load_recipe(str(merged))
    wait_until(lambda: "not a bake" in page.recipe_label.text())
    page.load_recipe(str(files[0]))
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    assert "Anima Merger Studio" in page.recipe_label.text() and page.load_button.isEnabled()


def test_an_unexpected_failure_while_loading_is_not_a_crash(
    page: BakePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str, folders: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.bake_page.load_recipe", broken)

    page.load_recipe(str(tmp_path / "x.safetensors"))
    wait_until(lambda: "unexpected" in page.recipe_label.text())

    assert "boom" not in page.recipe_label.text()


def test_the_load_button_asks_for_a_file(
    page: BakePage, monkeypatch: pytest.MonkeyPatch, files: tuple[Path, list[Path]]
) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(files[0]), ""))
    page.load_button.click()
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    page.recipe_label.setText("kept")
    page.load_button.click()
    assert page.recipe_label.text() == "kept"


def test_the_merge_page_still_refuses_the_recipe_of_a_bake(
    window: MainWindow, files: tuple[Path, list[Path]], tmp_path: Path
) -> None:
    from .merge_helpers import page_of

    merge_page = page_of(window)
    real = baked_from(files, tmp_path / "made")

    merge_page.load_recipe(str(real))
    wait_until(lambda: "not a checkpoint merge" in merge_page.recipe_label.text())


# -- output and help ---------------------------------------------------------------------------


def test_the_output_dialog_never_asks_to_replace(
    page: BakePage, monkeypatch: pytest.MonkeyPatch, out: Path
) -> None:
    seen: dict[str, object] = {}

    def save(*args: object, **kwargs: object) -> tuple[str, str]:
        seen.update(kwargs)
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)

    page.fields.output.browse_button.click()

    assert page.fields.output.path() == str(out)
    assert seen["options"] == QFileDialog.Option.DontConfirmOverwrite


def test_every_option_has_a_help_button_with_a_card(window: MainWindow, page: BakePage) -> None:
    window.advanced_check.setChecked(True)
    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    assert {
        "bake.checkpoint",
        "bake.lora",
        "bake.strength",
        "bake.weights",
        "bake.source-blocks",
        "bake.precision",
        "bake.keep-prefix",
        "bake.no-hash",
        "bake.te-dir",
        "bake.out",
        "bake.check",
        "bake.limit.lora-list",
    } <= keys
    assert all(button.view().found for button in buttons)


# -- stale answers, a second load, the limit ------------------------------------------------------


def late_hashes(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """The hash of any file is a wrong digest that arrives when the returned event is set."""
    release = threading.Event()

    def slow(path: Path) -> str:
        release.wait(10)
        return "0" * 64

    monkeypatch.setattr("anima_merger.ui.bake_page.sha256_of_file", slow)
    return release


def load_with_pending_hashes(page: BakePage, real: Path, checkpoint: Path) -> None:
    page.fields.checkpoint.set_path(str(checkpoint))
    settle(page)
    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    wait_until(lambda: [r.picker.path() for r in rows_of(page)] != ["", ""])
    settle(page)


def test_a_late_hash_is_dropped_after_a_row_is_moved(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = late_hashes(monkeypatch)
    real = baked_from(files, tmp_path / "made")
    try:
        load_with_pending_hashes(page, real, files[0])
        rows_of(page)[0].down_button.click()
    finally:
        release.set()
    assert wait_for_calls(5000)
    wait_until(lambda: page.fields.checkpoint.warning_label.isVisible())
    QApplication.processEvents()

    assert [not r.picker.warning_label.isVisible() for r in rows_of(page)] == [True, True]
    assert page.recipe_label.text().count("different hash") == 1  # the checkpoint's only


def test_a_late_hash_is_dropped_after_a_row_is_removed_or_its_path_changes(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = late_hashes(monkeypatch)
    real = baked_from(files, tmp_path / "made")
    try:
        load_with_pending_hashes(page, real, files[0])
        first, second = rows_of(page)
        second.picker.set_path(str(make_lora(files[0].parent, "other.safetensors", seed=9)))
        first.remove_button.click()
    finally:
        release.set()
    assert wait_for_calls(5000)
    wait_until(lambda: page.fields.checkpoint.warning_label.isVisible())
    QApplication.processEvents()

    (left,) = rows_of(page)
    assert not left.picker.warning_label.isVisible()
    assert page.recipe_label.text().count("different hash") == 1  # the checkpoint's only


def test_a_second_load_forgets_and_releases_the_hash_calls_of_the_first(
    page: BakePage, files: tuple[Path, list[Path]], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = late_hashes(monkeypatch)
    real = baked_from(files, tmp_path / "made")
    try:
        load_with_pending_hashes(page, real, files[0])
        old = list(page.recipe._hash_calls.values())
        assert len(old) == 3

        page.load_recipe(str(real))
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

        assert page.recipe.hash_call_count() == 0 and not any(valid(call) for call in old)
        wait_until(lambda: len(page.recipe._hash_calls) == 3)
        assert not any(call in old for call in page.recipe._hash_calls.values())
    finally:
        release.set()
    assert wait_for_calls(5000)
    wait_until(lambda: page.fields.checkpoint.warning_label.isVisible())
    assert page.recipe.hash_call_count() == 3


def test_twenty_five_loras_make_the_exact_command(
    page: BakePage, fake: FakeMerge, files: tuple[Path, list[Path]], out: Path
) -> None:
    rows = [BakeLoraRow(str(files[1][n % 2]), strength=str(n)) for n in range(1, 26)]
    page.fields.checkpoint.set_path(str(files[0]))
    page.fields.lora_list.set_rows(rows)
    page.fields.output.set_path(str(out))
    settle(page)
    groups: list[str] = []
    for n in range(1, 26):
        groups.append(f"--lora={files[1][n % 2]}")
        if n != 1:
            groups.append(f"--strength={float(n)!r}")

    page.start_button.click()
    wait_until(lambda: bool(fake.calls))

    assert page.todo_label.text() == ""
    assert fake.calls[0].args == ("bake", f"--out={out}", *groups, "--", str(files[0]))
    assert len(rows_of(page)) == MAX_BAKE_LORAS


def test_more_rows_than_the_limit_keep_the_first_ones_in_order(page: BakePage) -> None:
    rows = [BakeLoraRow(strength=str(n)) for n in range(MAX_BAKE_LORAS + 3)]

    page.fields.lora_list.set_rows(rows)

    assert [r.strength for r in page.fields.lora_list.rows()] == [
        str(n) for n in range(MAX_BAKE_LORAS)
    ]
