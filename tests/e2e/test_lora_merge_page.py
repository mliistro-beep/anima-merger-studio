"""The Merge LoRA page in the real window: modes, validation, rows, check, start, recipe, help."""

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from anima_merger.core.lora_rank_rules import RankMethod, RankRule
from anima_merger.core.source_limits import MAX_MERGE_LORAS
from anima_merger.jobs.spec import equivalent_command
from anima_merger.ui.lora_merge_page import LoraMergePage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.bake_form import BakeLoraRow
from tests.unit.lora_merge_helpers import entry, make_lora, merge

from .helpers import wait_until
from .lora_merge_helpers import fill, lora_merge_page_of, make_files, rows_of, settle
from .merge_helpers import FakeMerge


@pytest.fixture
def page(window: MainWindow) -> LoraMergePage:
    return lora_merge_page_of(window)


@pytest.fixture
def files(tmp_path: Path) -> list[Path]:
    return make_files(tmp_path / "models")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "merged.safetensors"


# -- modes -------------------------------------------------------------------------------------


def test_simple_mode_shows_the_basics_and_the_strength_only(page: LoraMergePage) -> None:
    fields, row = page.fields, rows_of(page)[0]

    assert len(rows_of(page)) == 2
    assert row.picker.isVisible() and row.strength_edit.isVisible()
    assert fields.mode_combo.isVisible() and fields.rank_edit.isVisible()
    assert fields.output.isVisible() and fields.mode_words_label.isVisible()
    assert "Concat puts the ranks" in fields.mode_words_label.text()
    for hidden in (
        row.weights_button,
        row.source_combo,
        fields.method_combo,
        fields.param_edit,
        fields.no_te_check,
        fields.metadata_combo,
        fields.format_combo,
        fields.precision_combo,
        fields.no_hash_check,
    ):
        assert not hidden.isVisible()


def test_advanced_mode_shows_everything(window: MainWindow, page: LoraMergePage) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    QApplication.processEvents()

    for row in rows_of(page):
        assert row.weights_button.isVisible() and row.source_combo.isVisible()
    for shown in (fields.method_combo, fields.param_edit, fields.no_te_check, fields.no_hash_check):
        assert shown.isVisible()
    assert fields.metadata_combo.isVisible() and fields.format_combo.isVisible()
    assert fields.precision_combo.isVisible()
    window.advanced_check.setChecked(False)
    assert not fields.method_combo.isVisible()


def test_the_rank_and_its_rule_are_on_only_where_the_command_takes_them(
    window: MainWindow, page: LoraMergePage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    assert not fields.rank_edit.isEnabled() and not fields.method_combo.isEnabled()
    assert not fields.param_edit.isEnabled()

    fields.mode_combo.select("svd")
    assert fields.rank_edit.isEnabled() and fields.method_combo.isEnabled()
    assert not fields.param_edit.isEnabled()  # fixed: no number
    assert "SVD reduces the sum" in fields.mode_words_label.text()
    fields.method_combo.select("sv_ratio")
    assert fields.param_edit.isEnabled()
    fields.mode_combo.select("concat")
    assert not fields.param_edit.isEnabled()
    form = fields.current_form()
    assert form.rank_method == "sv_ratio"  # the values stay as they were


def test_hidden_values_are_noted_in_simple_mode_and_kept(
    window: MainWindow, page: LoraMergePage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    fields.precision_combo.select("bf16")
    fields.no_te_check.setChecked(True)
    rows_of(page)[0].source_combo.setCurrentIndex(2)

    window.advanced_check.setChecked(False)

    assert fields.hidden_note.isVisible()
    note = fields.hidden_note.text()
    assert "output precision bf16" in note and "the text encoder part is left out" in note
    assert "generation of LoRA 1: 40 blocks" in note
    window.advanced_check.setChecked(True)
    assert fields.current_form().precision == "bf16" and not fields.hidden_note.isVisible()


# -- validation --------------------------------------------------------------------------------


def test_a_new_page_says_what_is_missing_and_cannot_run(page: LoraMergePage) -> None:
    settle(page)
    text = page.todo_label.text()

    assert "Choose the file of LoRA 1" in text and "Choose the file of LoRA 2" in text
    assert "Choose where" in text
    assert not page.check_button.isEnabled() and not page.start_button.isEnabled()
    assert page.start_button.toolTip()


def test_a_good_form_can_run(page: LoraMergePage, files: list[Path], out: Path) -> None:
    fill(page, files, out)

    assert page.todo_label.text() == ""
    assert page.check_button.isEnabled() and page.start_button.isEnabled()


def test_one_lora_is_enough(page: LoraMergePage, files: list[Path], out: Path) -> None:
    fill(page, files[:1], out)

    assert page.todo_label.text() == "" and page.start_button.isEnabled()


def test_a_checkpoint_is_told_it_is_not_a_lora(
    page: LoraMergePage, files: list[Path], out: Path, tmp_path: Path
) -> None:
    from tests.unit.merge_helpers import ckpt

    fill(page, [files[0], ckpt(files[0].parent, "ckpt.safetensors")], out)

    assert "LoRA 2 cannot be used yet" in page.todo_label.text()
    assert "needs a LoRA" in rows_of(page)[1].picker.summary_label.text()
    assert not page.start_button.isEnabled()


def test_svd_needs_a_rank_and_a_method_its_number(
    page: LoraMergePage, files: list[Path], out: Path
) -> None:
    fill(page, files, out)
    fields = page.fields

    fields.mode_combo.select("svd")
    settle(page)
    assert "The svd mode needs a rank" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    fields.rank_edit.setText("32")
    settle(page)
    assert page.todo_label.text() == ""
    fields.method_combo.select("sv_fro")
    settle(page)
    assert "The rank method needs a number" in page.todo_label.text()
    fields.param_edit.setText("1.5")
    settle(page)
    assert "above 0 and at most 1" in page.todo_label.text()
    fields.param_edit.setText("0.95")
    settle(page)
    assert page.todo_label.text() == "" and page.start_button.isEnabled()


def test_a_bad_strength_and_an_existing_output_are_told(
    window: MainWindow, page: LoraMergePage, files: list[Path], out: Path
) -> None:
    fill(page, files, out)
    rows_of(page)[0].strength_edit.setText("0,5")
    out.write_bytes(b"x")
    settle(page)

    text = page.todo_label.text()
    assert "strength of LoRA 1" in text and "written with a point" in text
    assert "already exists" in text and not page.start_button.isEnabled()
    rows_of(page)[0].strength_edit.setText("-1e-05")
    out.unlink()
    settle(page)
    assert page.todo_label.text() == ""


def test_peft_with_a_text_encoder_part_is_told_before_running(
    window: MainWindow, page: LoraMergePage, tmp_path: Path, out: Path
) -> None:
    window.advanced_check.setChecked(True)
    folder = tmp_path / "te"
    folder.mkdir()
    with_te = make_lora(folder, "te.safetensors", text_encoder=True)
    fill(page, [with_te, make_files(tmp_path / "more")[0]], out)
    page.fields.format_combo.select("peft")
    settle(page)

    assert "these LoRAs have one: LoRA 1." in page.todo_label.text()
    assert "The PEFT format cannot hold a text encoder part" in page.todo_label.text()
    page.fields.no_te_check.setChecked(True)
    settle(page)
    assert page.todo_label.text() == ""


# -- generations and the weights editor ---------------------------------------------------------


def test_the_weights_follow_the_generation_the_merge_ends_in(
    window: MainWindow, page: LoraMergePage, tmp_path: Path, out: Path
) -> None:
    window.advanced_check.setChecked(True)
    folder = tmp_path / "gens"
    folder.mkdir()
    small = make_lora(folder, "small.safetensors", blocks=28, seed=1)
    big = make_lora(folder, "big.safetensors", blocks=40, seed=2)
    first = rows_of(page)[0]
    assert not first.weights_button.isEnabled() and "Choose usable LoRAs" in (
        first.weights_button.toolTip()
    )

    fill(page, [small, big], out)
    first = rows_of(page)[0]

    assert page.fields.target_blocks() == 40
    assert first.weights_button.isEnabled()
    assert page.fields.generation_label.isVisible()
    assert "merge ends in 40 blocks" in page.fields.generation_label.text()
    first.weights_button.click()
    dialog = first.weights_dialog
    assert dialog is not None and len(dialog.editor.spins) == 40 + 4  # the 40-block layout
    dialog.editor.set_text("blocks.35=0.5")
    dialog.accept()
    settle(page)
    assert page.todo_label.text() == ""  # block 35 exists in the 40-block merge


def test_weights_written_for_the_small_lora_are_refused_with_the_reason(
    page: LoraMergePage, tmp_path: Path, out: Path
) -> None:
    folder = tmp_path / "gens"
    folder.mkdir()
    small = make_lora(folder, "small.safetensors", blocks=28, seed=1)
    big = make_lora(folder, "big.safetensors", blocks=40, seed=2)
    page.fields.lora_list.set_rows(
        [BakeLoraRow(str(small), weights=",".join(["1"] * 32)), BakeLoraRow(str(big))]
    )
    page.fields.output.set_path(str(out))
    settle(page)

    text = page.todo_label.text()

    assert "LoRA 1, weights:" in text and "ends in 40 blocks because of LoRA 2" in text
    assert not page.start_button.isEnabled()
    assert page.fields.current_form().loras[0].weights == ",".join(["1"] * 32)  # kept as typed


def test_a_chosen_generation_decides_and_a_wrong_one_is_told(
    page: LoraMergePage, tmp_path: Path, out: Path
) -> None:
    folder = tmp_path / "gens"
    folder.mkdir()
    small = make_lora(folder, "small.safetensors", blocks=28, seed=1)
    big = make_lora(folder, "big.safetensors", blocks=40, seed=2)
    page.fields.lora_list.set_rows(
        [BakeLoraRow(str(small), source_blocks="52"), BakeLoraRow(str(big), source_blocks="28")]
    )
    page.fields.output.set_path(str(out))
    settle(page)

    assert page.fields.target_blocks() == 52
    assert "Choose 40 or more, or Automatic" in page.todo_label.text()


# -- rows --------------------------------------------------------------------------------------


def test_the_list_stops_at_the_limit_and_says_why(page: LoraMergePage) -> None:
    lora_list = page.fields.lora_list

    for _ in range(MAX_MERGE_LORAS - 2):
        assert lora_list.add_row()

    assert len(rows_of(page)) == MAX_MERGE_LORAS
    assert not lora_list.add_button.isEnabled()
    assert f"at most {MAX_MERGE_LORAS}" in lora_list.add_button.toolTip()
    assert "their updates add up" in lora_list.count_label.text()
    assert not lora_list.add_row()


# -- check and start ----------------------------------------------------------------------------


def expected(files: list[Path], out: Path, *middle: str, check: bool = False) -> tuple[str, ...]:
    return (
        "lora-merge",
        f"--out={out}",
        f"--lora={files[0]}",
        f"--lora={files[1]}",
        *middle,
        *(("--check",) if check else ()),
    )


def test_check_runs_lora_merge_check_and_shows_its_text(
    page: LoraMergePage, fake: FakeMerge, files: list[Path], out: Path
) -> None:
    fake.check_lines = ["LoRA merge: 2 LoRAs", "Check passed: 0 errors."]
    fill(page, files, out)

    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())

    assert [call.args for call in fake.calls] == [expected(files, out, check=True)]
    assert page.check_view.toPlainText() == "LoRA merge: 2 LoRAs\nCheck passed: 0 errors."
    assert not out.exists() and page.check_button.isEnabled()


def test_a_check_that_finds_errors_says_so(
    page: LoraMergePage, fake: FakeMerge, files: list[Path], out: Path
) -> None:
    fake.check_lines = ["error: the LoRAs have modules of different sizes"]
    fake.exit_code = 1
    fill(page, files, out)

    page.check_button.click()
    wait_until(lambda: "LoRA merge would not start" in page.check_headline_label.text())

    assert "different sizes" in page.check_view.toPlainText()


def test_start_queues_the_same_arguments_and_shows_the_command(
    page: LoraMergePage, fake: FakeMerge, files: list[Path], out: Path
) -> None:
    fill(page, files, out)
    rows_of(page)[1].strength_edit.setText("0.4")
    settle(page)
    args = (*expected(files, out), "--strength=0.4")

    page.start_button.click()
    assert page.command_view.text() == equivalent_command(args)
    wait_until(lambda: "File written" in page.result_label.text())

    assert [call.args for call in fake.calls] == [args]
    assert str(out) in page.result_label.text() and page.show_recipe_button.isVisible()
    page.command_view.copy_button.click()
    assert QApplication.clipboard().text() == page.command_view.text()


def test_svd_and_the_advanced_options_reach_the_command(
    window: MainWindow, page: LoraMergePage, fake: FakeMerge, files: list[Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, files, out)
    first, second = rows_of(page)
    first.strength_edit.setText("-0.5")
    second.source_combo.setCurrentIndex(1)
    second.weights_button.click()
    assert second.weights_dialog is not None
    second.weights_dialog.editor.set_text("global=0.5, blocks.0-3=0.25")
    second.weights_dialog.accept()
    fields = page.fields
    fields.mode_combo.select("svd")
    fields.rank_edit.setText("32")
    fields.method_combo.select("sv_cumulative")
    fields.param_edit.setText("0.95")
    fields.no_te_check.setChecked(True)
    fields.metadata_combo.select("minimal")
    fields.format_combo.select("peft")
    fields.precision_combo.select("fp16")
    fields.no_hash_check.setChecked(True)
    settle(page)
    assert page.todo_label.text() == ""

    page.start_button.click()
    wait_until(lambda: bool(fake.calls))

    assert fake.calls[0].args == (
        "lora-merge",
        f"--out={out}",
        f"--lora={files[0]}",
        "--strength=-0.5",
        f"--lora={files[1]}",
        "--weights=global=0.5, blocks.0-3=0.25",
        "--source-blocks=28",
        "--mode=svd",
        "--rank=32",
        "--rank-method=sv_cumulative",
        "--rank-param=0.95",
        "--no-te",
        "--metadata=minimal",
        "--format=peft",
        "--precision=fp16",
        "--no-hash",
    )


def test_the_queue_shows_the_job_and_the_buttons_wait_while_it_runs(
    window: MainWindow, page: LoraMergePage, fake: FakeMerge, files: list[Path], out: Path
) -> None:
    fake.gate.clear()
    fill(page, files, out)
    try:
        page.start_button.click()
        assert not page.start_button.isEnabled() and not page.check_button.isEnabled()
        assert "still running" in page.start_button.toolTip()
    finally:
        fake.gate.set()
    wait_until(lambda: page.start_button.isEnabled())

    labels = [job.label for job in window.worker.queue.snapshots()]
    assert labels == ["Merge LoRAs into merged.safetensors"]


def test_a_failed_merge_says_what_to_do_and_a_closed_worker_is_told(
    window: MainWindow, page: LoraMergePage, fake: FakeMerge, files: list[Path], out: Path
) -> None:
    fake.exit_code = 1
    fill(page, files, out)

    page.start_button.click()
    wait_until(lambda: "failed" in page.result_label.text())

    assert "Queue page" in page.result_label.text() and not page.show_recipe_button.isVisible()
    window.worker.shutdown()
    page.start_button.click()
    assert "closing" in page.result_label.text()


def test_the_page_never_sends_what_the_form_refuses(page: LoraMergePage) -> None:
    page._submit("start")  # an empty form: the page says why and sends nothing

    assert "no output file" in page.result_label.text()


def test_the_recipe_of_the_written_file_can_be_shown(
    page: LoraMergePage, fake: FakeMerge, files: list[Path], out: Path, tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    fake.produce = merge(made, [entry(files[0], 0.5), entry(files[1])])[1]
    fill(page, files, out)
    page.start_button.click()
    wait_until(lambda: page.show_recipe_button.isVisible())

    page.show_recipe_button.click()
    wait_until(lambda: page.recipe_dialog is not None)

    dialog = page.recipe_dialog
    assert isinstance(dialog, RecipeDialog)
    assert "strength 0.5" in dialog.view.text()
    dialog.close()


def test_a_failed_recipe_report_is_told(
    page: LoraMergePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.lora_merge_page.recipe_report", broken)
    page._written = tmp_path / "x.safetensors"
    page._show_recipe()
    wait_until(lambda: "unexpected" in page.result_label.text())
    page._written = None
    page._show_recipe()  # nothing written: nothing happens


# -- recipe load --------------------------------------------------------------------------------


def merged_from(files: list[Path], folder: Path, **options: Any) -> Path:
    folder.mkdir(exist_ok=True)
    entries = [entry(files[0], 0.8, None, 28), entry(files[1], -0.5)]
    return merge(folder, entries, **options)[1]


def test_a_recipe_fills_the_form_in_advanced_mode(
    window: MainWindow, page: LoraMergePage, files: list[Path], tmp_path: Path
) -> None:
    real = merged_from(files, tmp_path / "made", mode="svd", rank=8, file_format="peft")
    window.advanced_check.setChecked(True)
    page.fields.output.set_path("/kept/out.safetensors")

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    form = page.fields.current_form()
    assert [r.path for r in form.loras] == ["", ""]  # not beside it, not in the form
    assert [(r.strength, r.source_blocks) for r in form.loras] == [("0.8", "28"), ("-0.5", "")]
    assert (form.mode, form.rank, form.file_format) == ("svd", "8", "peft")
    assert form.out == "/kept/out.safetensors"
    assert "Not found" in page.recipe_label.text()
    assert page.fields.rank_edit.isEnabled()


def test_the_files_beside_the_recipe_are_found_and_the_hash_difference_is_told(
    page: LoraMergePage, files: list[Path], tmp_path: Path
) -> None:
    real = merged_from(files, tmp_path / "made")
    other = tmp_path / "other"
    other.mkdir()
    make_lora(other, files[0].name, seed=9)  # same name and layout, other content
    page.fields.lora_list.set_rows([BakeLoraRow(str(other / files[0].name))])
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    wait_until(lambda: "different hash" in rows_of(page)[0].picker.warning_label.text())
    settle(page)

    assert page.fields.current_form().loras[0].path == str(other / files[0].name)
    assert "same name, different file" in page.recipe_label.text()


def test_files_found_in_the_chosen_folders_load_without_a_warning(
    page: LoraMergePage, files: list[Path], tmp_path: Path
) -> None:
    real = merged_from(files, tmp_path / "made")
    page.fields.lora_list.set_rows([BakeLoraRow(str(files[0]))])
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)
    wait_until(lambda: [r.picker.path() for r in rows_of(page)] == [str(p) for p in files])

    assert not any(r.picker.warning_label.isVisible() for r in rows_of(page))


def test_a_recipe_in_simple_mode_is_noted_not_lost(
    page: LoraMergePage, files: list[Path], tmp_path: Path
) -> None:
    real = merged_from(files, tmp_path / "made", file_format="peft", include_text_encoder=False)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    assert page.fields.hidden_note.isVisible()
    note = page.fields.hidden_note.text()
    assert "LoRA format peft" in note and "generation of LoRA 1: 28 blocks" in note


def test_other_files_are_told_in_plain_words(
    page: LoraMergePage, files: list[Path], tmp_path: Path
) -> None:
    from tests.unit.merge_helpers import ckpt
    from tests.unit.merge_helpers import merge as merge_checkpoints

    folder = tmp_path / "m2"
    folder.mkdir()
    _, merged = merge_checkpoints(
        folder, [ckpt(folder, "a.safetensors"), ckpt(folder, "b.safetensors", seed=2)]
    )

    page.load_recipe(str(merged))
    wait_until(lambda: "not a LoRA merge" in page.recipe_label.text())
    page.load_recipe(str(files[0]))
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    assert "Anima Merger Studio" in page.recipe_label.text() and page.load_button.isEnabled()


def test_an_unexpected_failure_while_loading_is_not_a_crash(
    page: LoraMergePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str, folders: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.lora_merge_page.load_recipe", broken)

    page.load_recipe(str(tmp_path / "x.safetensors"))
    wait_until(lambda: "unexpected" in page.recipe_label.text())

    assert "boom" not in page.recipe_label.text()


def test_the_load_button_asks_for_a_file(
    page: LoraMergePage, monkeypatch: pytest.MonkeyPatch, files: list[Path]
) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(files[0]), ""))
    page.load_button.click()
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    page.recipe_label.setText("kept")
    page.load_button.click()
    assert page.recipe_label.text() == "kept"


def test_the_bake_and_merge_pages_still_refuse_the_recipe_of_a_lora_merge(
    window: MainWindow, files: list[Path], tmp_path: Path
) -> None:
    from .bake_helpers import bake_page_of
    from .merge_helpers import page_of

    real = merged_from(files, tmp_path / "made")
    merge_page = page_of(window)
    merge_page.load_recipe(str(real))
    wait_until(lambda: "not a checkpoint merge" in merge_page.recipe_label.text())
    bake_page = bake_page_of(window)
    bake_page.load_recipe(str(real))
    wait_until(lambda: "not a bake" in bake_page.recipe_label.text())


# -- output and help ---------------------------------------------------------------------------


def test_the_output_dialog_never_asks_to_replace(
    page: LoraMergePage, monkeypatch: pytest.MonkeyPatch, out: Path
) -> None:
    seen: dict[str, object] = {}

    def save(*args: object, **kwargs: object) -> tuple[str, str]:
        seen.update(kwargs)
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)

    page.fields.output.browse_button.click()

    assert page.fields.output.path() == str(out)
    assert seen["options"] == QFileDialog.Option.DontConfirmOverwrite


def test_every_option_has_a_help_button_with_a_card(
    window: MainWindow, page: LoraMergePage
) -> None:
    window.advanced_check.setChecked(True)
    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    assert {
        f"lora-merge.{name}"
        for name in (
            "lora",
            "strength",
            "weights",
            "source-blocks",
            "mode",
            "rank",
            "rank-method",
            "rank-param",
            "no-te",
            "metadata",
            "format",
            "precision",
            "no-hash",
            "out",
            "check",
            "limit.lora-list",
        )
    } <= keys
    assert all(button.view().found for button in buttons)


# -- stale answers --------------------------------------------------------------------------------


def test_a_late_hash_of_a_lora_that_was_replaced_is_dropped(
    page: LoraMergePage, files: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    release = threading.Event()

    def slow(path: Path) -> str:
        release.wait(10)
        return "0" * 64

    monkeypatch.setattr("anima_merger.ui.lora_merge_page.sha256_of_file", slow)
    real = merged_from(files, tmp_path / "made")
    page.fields.lora_list.set_rows([BakeLoraRow(str(files[0]))])
    settle(page)
    try:
        page.load_recipe(str(real))
        wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
        wait_until(lambda: [r.picker.path() for r in rows_of(page)] == [str(p) for p in files])
        rows_of(page)[1].picker.set_path(str(make_lora(files[0].parent, "o.safetensors", seed=9)))
    finally:
        release.set()
    from anima_merger.ui.background_call import wait_for_calls

    assert wait_for_calls(5000)
    wait_until(lambda: rows_of(page)[0].picker.warning_label.isVisible())
    QApplication.processEvents()

    assert not rows_of(page)[1].picker.warning_label.isVisible()
    assert page.recipe_label.text().count("different hash") == 1


def test_a_recipe_with_a_rule_loads_the_rule(
    window: MainWindow, page: LoraMergePage, files: list[Path], tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    real = merged_from(
        files, tmp_path / "made", mode="svd", rank_rule=RankRule(RankMethod.SV_FRO, 0.9, 16)
    )

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    form = page.fields.current_form()
    assert (form.rank, form.rank_method, form.rank_param) == ("16", "sv_fro", "0.9")
    assert page.fields.param_edit.isEnabled()
