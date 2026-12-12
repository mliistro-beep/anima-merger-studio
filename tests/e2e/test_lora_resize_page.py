"""The Resize LoRA page in the real window: modes, validation, check, start, table, recipe, help."""

from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from anima_merger.core.lora_rank_rules import RankRule
from anima_merger.jobs.events import JobEvent, LineEvent
from anima_merger.jobs.runner import JobOutcome, JobResult
from anima_merger.jobs.spec import JobSpec, equivalent_command
from anima_merger.ui.lora_resize_page import LoraResizePage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.widgets.help_card import HelpButton
from tests.unit.lora_merge_helpers import entry, make_lora, merge
from tests.unit.lora_resize_helpers import fixed, resize, sv_fro

from .conftest import MakeWindow
from .helpers import close_and_delete, wait_until
from .lora_resize_helpers import fill, lora_resize_page_of, make_source, settle
from .merge_helpers import FakeMerge


@pytest.fixture
def page(window: MainWindow) -> LoraResizePage:
    return lora_resize_page_of(window)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    return make_source(tmp_path / "models")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "small.safetensors"


# -- modes -------------------------------------------------------------------------------------


def test_simple_mode_shows_the_lora_the_rank_and_the_output_only(page: LoraResizePage) -> None:
    fields = page.fields

    assert fields.lora.isVisible() and fields.rank_edit.isVisible() and fields.output.isVisible()
    for hidden in (
        fields.method_combo,
        fields.param_edit,
        fields.source_combo,
        fields.no_te_check,
        fields.metadata_combo,
        fields.format_combo,
        fields.precision_combo,
        fields.no_hash_check,
        fields.csv,
    ):
        assert not hidden.isVisible()
    assert page.start_button.isVisible() and page.check_button.isVisible()


def test_advanced_mode_shows_everything(window: MainWindow, page: LoraResizePage) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    QApplication.processEvents()

    for shown in (
        fields.method_combo,
        fields.param_edit,
        fields.source_combo,
        fields.no_te_check,
        fields.metadata_combo,
        fields.format_combo,
        fields.precision_combo,
        fields.no_hash_check,
        fields.csv,
    ):
        assert shown.isVisible()
    window.advanced_check.setChecked(False)
    assert not fields.csv.isVisible()


def test_the_number_of_the_method_is_on_only_for_a_method_that_takes_it(
    window: MainWindow, page: LoraResizePage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    assert fields.rank_edit.isEnabled() and not fields.param_edit.isEnabled()
    fixed_words = fields.rank_words_label.text()

    fields.method_combo.select("sv_ratio")

    assert fields.param_edit.isEnabled() and fields.rank_edit.isEnabled()
    assert "the most a module may get" in fields.rank_words_label.text()
    assert fields.rank_words_label.text() != fixed_words
    assert "keeps its own rank" in fixed_words
    fields.method_combo.select("fixed")
    assert not fields.param_edit.isEnabled()
    fields.param_edit.setText("2")
    assert fields.current_form().rank_param == "2"  # the value stays as it was


def test_hidden_values_are_noted_in_simple_mode_and_kept(
    window: MainWindow, page: LoraResizePage, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    fields.precision_combo.select("bf16")
    fields.no_te_check.setChecked(True)
    fields.csv.set_path(str(tmp_path / "t.csv"))
    fields.source_combo.select("40")

    window.advanced_check.setChecked(False)

    assert fields.hidden_note.isVisible()
    note = fields.hidden_note.text()
    assert "output precision bf16" in note and "the text encoder part is left out" in note
    assert "a table of the modules is written to 't.csv'" in note
    assert "the generation the LoRA is made for: 40 blocks" in note
    window.advanced_check.setChecked(True)
    assert fields.current_form().precision == "bf16" and not fields.hidden_note.isVisible()


# -- validation --------------------------------------------------------------------------------


def test_a_new_page_says_what_is_missing_and_cannot_run(page: LoraResizePage) -> None:
    settle(page)
    text = page.todo_label.text()

    assert "Choose the LoRA to resize" in text and "fixed rank method needs a rank" in text
    assert "Choose where" in text
    assert not page.check_button.isEnabled() and not page.start_button.isEnabled()
    assert page.start_button.toolTip()


def test_a_good_form_can_run(page: LoraResizePage, source: Path, out: Path) -> None:
    fill(page, source, out)

    assert page.todo_label.text() == ""
    assert page.check_button.isEnabled() and page.start_button.isEnabled()


def test_the_rank_is_needed_with_fixed_and_only_a_maximum_with_a_method(
    window: MainWindow, page: LoraResizePage, source: Path, out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, source, out, rank="")
    assert "fixed rank method needs a rank" in page.todo_label.text()
    assert not page.start_button.isEnabled()

    page.fields.method_combo.select("sv_fro")
    settle(page)
    assert "needs a number" in page.todo_label.text()
    page.fields.param_edit.setText("1.5")
    settle(page)
    assert "above 0 and at most 1" in page.todo_label.text()
    page.fields.param_edit.setText("0.95")
    settle(page)
    assert page.todo_label.text() == "" and page.start_button.isEnabled()  # no rank: the largest
    page.fields.rank_edit.setText("0")
    settle(page)
    assert "1 to 4096" in page.todo_label.text()


def test_a_rank_above_the_one_of_the_file_is_not_refused(
    page: LoraResizePage, source: Path, out: Path
) -> None:
    fill(page, source, out, rank="4096")

    assert page.todo_label.text() == "" and page.start_button.isEnabled()


def test_a_checkpoint_is_told_it_is_not_a_lora(
    page: LoraResizePage, tmp_path: Path, out: Path
) -> None:
    from tests.unit.merge_helpers import ckpt

    fill(page, ckpt(tmp_path, "ckpt.safetensors"), out)

    assert "The LoRA cannot be used yet" in page.todo_label.text()
    assert "needs a LoRA" in page.fields.lora.summary_label.text()
    assert not page.start_button.isEnabled()


def test_an_existing_output_is_told(page: LoraResizePage, source: Path, out: Path) -> None:
    out.write_bytes(b"x")

    fill(page, source, out)

    assert "already exists" in page.todo_label.text() and not page.start_button.isEnabled()
    out.unlink()
    page.fields.rank_edit.setText("2")  # the form is checked again when a field changes
    settle(page)
    assert page.todo_label.text() == ""


def test_a_generation_below_the_blocks_of_the_file_stays_selected_and_is_told(
    window: MainWindow, page: LoraResizePage, tmp_path: Path, out: Path
) -> None:
    window.advanced_check.setChecked(True)
    big = make_lora(make_source(tmp_path / "models").parent, "big.safetensors", blocks=40)
    small = make_source(tmp_path / "models")
    page.fields.lora.set_path(str(small))
    page.fields.rank_edit.setText("2")
    page.fields.output.set_path(str(out))
    page.fields.source_combo.select("28")
    settle(page)
    combo = page.fields.source_combo
    assert page.todo_label.text() == "" and combo.enabled_values() == ["", "28", "40", "52"]

    page.fields.lora.set_path(str(big))
    settle(page)

    assert combo.enabled_values() == ["", "40", "52"]
    assert "only a generation of 40 blocks or more has" in combo.switched_off()[0][1]
    assert combo.value() == "28"  # never changed on its own
    assert "only a generation of 40 blocks or more has" in page.todo_label.text()
    assert not page.start_button.isEnabled()


def test_peft_with_a_text_encoder_part_is_told_before_running(
    window: MainWindow, page: LoraResizePage, tmp_path: Path, out: Path
) -> None:
    window.advanced_check.setChecked(True)
    folder = tmp_path / "te"
    folder.mkdir()
    fill(page, make_lora(folder, "te.safetensors", text_encoder=True), out)
    page.fields.format_combo.select("peft")
    settle(page)

    assert "The PEFT format cannot hold a text encoder part" in page.todo_label.text()
    assert "Advanced mode" in page.todo_label.text()
    page.fields.no_te_check.setChecked(True)
    settle(page)
    assert page.todo_label.text() == ""


def test_the_table_file_is_checked_in_the_form(
    window: MainWindow, page: LoraResizePage, source: Path, out: Path, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, source, out)
    csv = page.fields.csv

    csv.set_path(str(tmp_path / "table.txt"))
    settle(page)
    assert "must end in .csv" in page.todo_label.text()
    (tmp_path / "there.csv").write_text("x")
    csv.set_path(str(tmp_path / "there.csv"))
    settle(page)
    assert "already exists" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    assert page.check_button.isEnabled()  # a check never writes the table
    page.fields.rank_edit.setText("abc")
    settle(page)
    assert not page.check_button.isEnabled()  # another field is wrong too
    fill(page, source, out)
    csv.set_path(str(tmp_path / "nofolder" / "t.csv"))
    settle(page)
    assert "folder does not exist" in page.todo_label.text()
    csv.set_path(str(out))
    settle(page)
    assert "must not be the output LoRA" in page.todo_label.text()
    csv.set_path(str(tmp_path / "table.csv"))
    settle(page)
    assert page.todo_label.text() == "" and page.start_button.isEnabled()


# -- check and start ----------------------------------------------------------------------------


def expected(source: Path, out: Path, *middle: str, check: bool = False) -> tuple[str, ...]:
    return (
        "lora-resize",
        f"--out={out}",
        "--rank=1",
        *middle,
        *(("--check",) if check else ()),
        "--",
        str(source),
    )


def test_check_runs_lora_resize_check_and_shows_its_text(
    page: LoraResizePage, fake: FakeMerge, source: Path, out: Path
) -> None:
    fake.check_lines = ["LoRA resize: style.safetensors", "Check passed: 0 errors."]
    fill(page, source, out)

    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())

    assert [call.args for call in fake.calls] == [expected(source, out, check=True)]
    assert "No LoRA was written" in page.check_headline_label.text()
    assert "table" not in page.check_headline_label.text()
    assert (
        page.check_view.toPlainText() == "LoRA resize: style.safetensors\nCheck passed: 0 errors."
    )
    assert not out.exists() and page.check_button.isEnabled()


def test_the_check_button_says_it_reads_the_factors_and_reports_the_energy(
    page: LoraResizePage, source: Path, out: Path
) -> None:
    fill(page, source, out)

    tip = page.check_button.toolTip()

    assert "Read the factors" in tip and "energy" in tip and "takes longer" in tip
    assert "Nothing is written" in tip and "written by Start" in tip


def test_a_check_that_finds_errors_says_so(
    page: LoraResizePage, fake: FakeMerge, source: Path, out: Path
) -> None:
    fake.check_lines = ["error: the destination is refused"]
    fake.exit_code = 1
    fill(page, source, out)

    page.check_button.click()
    wait_until(lambda: "LoRA resize would not start" in page.check_headline_label.text())

    assert "destination is refused" in page.check_view.toPlainText()


def test_a_check_leaves_the_table_out_and_start_sends_it(
    window: MainWindow,
    page: LoraResizePage,
    fake: FakeMerge,
    source: Path,
    out: Path,
    tmp_path: Path,
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, source, out)
    page.fields.csv.set_path(str(tmp_path / "table.csv"))
    settle(page)

    page.check_button.click()
    wait_until(lambda: "passed" in page.check_headline_label.text())
    # no settle: a check changes nothing in the form, so the buttons must be ready at once
    assert page.start_button.isEnabled() and page.check_button.isEnabled()
    assert page.todo_label.text() == ""
    page.check_button.click()  # a second check, as when trying another rank
    wait_until(lambda: len(fake.calls) == 2 and not page.tracker.is_busy())
    page.start_button.click()
    wait_until(lambda: len(fake.calls) == 3 and not page.tracker.is_busy())

    csv = f"--csv={tmp_path / 'table.csv'}"
    assert [call.args for call in fake.calls] == [
        expected(source, out, check=True),
        expected(source, out, check=True),
        expected(source, out, csv),
    ]
    assert "table" not in page.check_headline_label.text()


def test_start_queues_the_same_arguments_and_shows_the_command(
    page: LoraResizePage, fake: FakeMerge, source: Path, out: Path
) -> None:
    fill(page, source, out)
    args = expected(source, out)

    page.start_button.click()
    assert page.command_view.text() == equivalent_command(args)
    wait_until(lambda: "File written" in page.result_label.text())

    assert [call.args for call in fake.calls] == [args]
    assert str(out) in page.result_label.text() and page.show_recipe_button.isVisible()
    page.command_view.copy_button.click()
    assert QApplication.clipboard().text() == page.command_view.text()


def test_the_advanced_options_reach_the_command(
    window: MainWindow,
    page: LoraResizePage,
    fake: FakeMerge,
    source: Path,
    out: Path,
    tmp_path: Path,
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, source, out, rank="")
    fields = page.fields
    fields.method_combo.select("sv_cumulative")
    fields.param_edit.setText("0.95")
    fields.source_combo.select("40")
    fields.no_te_check.setChecked(True)
    fields.metadata_combo.select("minimal")
    fields.format_combo.select("peft")
    fields.precision_combo.select("fp16")
    fields.no_hash_check.setChecked(True)
    fields.csv.set_path(str(tmp_path / "table.csv"))
    settle(page)
    assert page.todo_label.text() == ""

    page.start_button.click()
    wait_until(lambda: bool(fake.calls))

    assert fake.calls[0].args == (
        "lora-resize",
        f"--out={out}",
        "--rank-method=sv_cumulative",
        "--rank-param=0.95",
        "--source-blocks=40",
        "--no-te",
        "--metadata=minimal",
        "--format=peft",
        "--precision=fp16",
        "--no-hash",
        f"--csv={tmp_path / 'table.csv'}",
        "--",
        str(source),
    )


def test_the_queue_shows_the_job_and_the_buttons_wait_while_it_runs(
    window: MainWindow, page: LoraResizePage, fake: FakeMerge, source: Path, out: Path
) -> None:
    fake.gate.clear()
    fill(page, source, out)
    try:
        page.start_button.click()
        assert not page.start_button.isEnabled() and not page.check_button.isEnabled()
        assert "still running" in page.start_button.toolTip()
    finally:
        fake.gate.set()
    wait_until(lambda: page.start_button.isEnabled())

    labels = [job.label for job in window.worker.queue.snapshots()]
    assert labels == ["Resize LoRA into small.safetensors"]


def test_a_failed_resize_says_what_to_do_and_a_closed_worker_is_told(
    window: MainWindow, page: LoraResizePage, fake: FakeMerge, source: Path, out: Path
) -> None:
    fake.exit_code = 1
    fill(page, source, out)

    page.start_button.click()
    wait_until(lambda: "failed" in page.result_label.text())

    assert "Queue page" in page.result_label.text() and not page.show_recipe_button.isVisible()
    window.worker.shutdown()
    page.start_button.click()
    assert "closing" in page.result_label.text()


def test_the_page_never_sends_what_the_form_refuses(page: LoraResizePage) -> None:
    page._submit("start")  # an empty form: the page says why and sends nothing

    assert "no LoRA to resize" in page.result_label.text()


def test_a_lora_written_but_not_its_table_is_told_with_the_file(
    make_window: MakeWindow, source: Path, out: Path, tmp_path: Path
) -> None:
    def run(
        spec: JobSpec, *, on_event: Callable[[JobEvent], None], cancel: Callable[[], bool]
    ) -> JobResult:
        out.write_bytes(b"made")
        on_event(LineEvent(stream="out", text=f"Written: {out} (4 B)"))
        return JobResult(JobOutcome.FAILED, 1, ("the CSV was not written",))

    window = make_window(run)
    window.show()
    page = lora_resize_page_of(window)
    window.advanced_check.setChecked(True)
    fill(page, source, out)
    page.fields.csv.set_path(str(tmp_path / "table.csv"))
    settle(page)

    page.start_button.click()
    wait_until(lambda: "table could not be written" in page.result_label.text())

    assert f"The LoRA was written at {out} and is complete and usable" in page.result_label.text()
    assert not page.show_recipe_button.isVisible()


def test_the_recipe_of_the_written_file_can_be_shown(
    page: LoraResizePage, fake: FakeMerge, source: Path, out: Path, tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    fake.produce = resize(made, source, sv_fro(0.9, 4))[1]
    fill(page, source, out)
    page.start_button.click()
    wait_until(lambda: page.show_recipe_button.isVisible())

    page.show_recipe_button.click()
    wait_until(lambda: page.recipe_dialog is not None)

    dialog = page.recipe_dialog
    assert isinstance(dialog, RecipeDialog)
    assert "sv_fro" in dialog.view.text()
    close_and_delete(dialog)
    wait_until(lambda: page.recipe_dialog is None)

    page.show_recipe_button.click()  # the window opens again after it was closed
    wait_until(lambda: page.recipe_dialog is not None)
    second = page.recipe_dialog
    assert second is not None and second.isVisible()

    page.show_recipe_button.click()  # and while it is open a new one takes its place
    wait_until(lambda: page.recipe_dialog not in (None, second))
    third = page.recipe_dialog
    assert third is not None and third.isVisible()
    close_and_delete(third)


def test_a_failed_recipe_report_is_told(
    page: LoraResizePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.lora_resize_page.recipe_report", broken)
    page._written = tmp_path / "x.safetensors"
    page._show_recipe()
    wait_until(lambda: "unexpected" in page.result_label.text())
    page._written = None
    page._show_recipe()  # nothing written: nothing happens


# -- recipe load --------------------------------------------------------------------------------


def resized_from(
    source: Path, folder: Path, rule: RankRule | None = None, **options: object
) -> Path:
    folder.mkdir(exist_ok=True)
    return resize(folder, source, rule or fixed(2), **options)[1]  # type: ignore[arg-type]


def test_a_recipe_fills_the_form_and_keeps_the_output_and_the_table(
    window: MainWindow, page: LoraResizePage, source: Path, tmp_path: Path
) -> None:
    real = resized_from(source, tmp_path / "made", sv_fro(0.9, 3), file_format="peft")
    window.advanced_check.setChecked(True)
    page.fields.output.set_path("/kept/out.safetensors")
    page.fields.csv.set_path("/kept/t.csv")

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    form = page.fields.current_form()
    assert form.lora == ""  # not beside it, not in the form
    assert (form.rank, form.rank_method, form.rank_param) == ("3", "sv_fro", "0.9")
    assert form.file_format == "peft" and form.out == "/kept/out.safetensors"
    assert form.csv == "/kept/t.csv"
    assert "Not found" in page.recipe_label.text()
    assert page.fields.param_edit.isEnabled()


def test_the_file_beside_the_recipe_is_found_and_the_hash_difference_is_told(
    page: LoraResizePage, source: Path, tmp_path: Path
) -> None:
    real = resized_from(source, tmp_path / "made")
    other = tmp_path / "other"
    other.mkdir()
    make_lora(other, source.name, rank=4, seed=9)  # same name and layout, other content
    page.fields.lora.set_path(str(other / source.name))
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    wait_until(lambda: "different hash" in page.fields.lora.warning_label.text())
    settle(page)

    assert page.fields.current_form().lora == str(other / source.name)
    assert "same name, different file" in page.recipe_label.text()


def test_a_file_found_in_the_chosen_folder_loads_without_a_warning(
    page: LoraResizePage, source: Path, tmp_path: Path
) -> None:
    real = resized_from(source, tmp_path / "made")
    page.fields.lora.set_path(str(source))
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    assert page.fields.current_form().lora == str(source)
    assert not page.fields.lora.warning_label.isVisible()


def test_a_recipe_in_simple_mode_is_noted_not_lost(
    page: LoraResizePage, source: Path, tmp_path: Path
) -> None:
    real = resized_from(source, tmp_path / "made", file_format="peft", include_text_encoder=False)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())

    assert page.fields.hidden_note.isVisible()
    assert "LoRA format peft" in page.fields.hidden_note.text()


def test_the_recipe_of_another_operation_is_refused_in_plain_words(
    page: LoraResizePage, source: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "m2"
    folder.mkdir()
    merged = merge(folder, [entry(source), entry(source)], name="lm.safetensors")[1]

    page.load_recipe(str(merged))
    wait_until(lambda: "not a LoRA resize" in page.recipe_label.text())
    assert "Open the page that made the file" in page.recipe_label.text()
    page.load_recipe(str(source))
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    assert "Anima Merger Studio" in page.recipe_label.text() and page.load_button.isEnabled()


def test_an_unexpected_failure_while_loading_is_not_a_crash(
    page: LoraResizePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def broken(path: str, folders: object) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr("anima_merger.ui.lora_resize_page.load_recipe", broken)

    page.load_recipe(str(tmp_path / "x.safetensors"))
    wait_until(lambda: "unexpected" in page.recipe_label.text())

    assert "boom" not in page.recipe_label.text()


def test_the_load_button_asks_for_a_file(
    page: LoraResizePage, monkeypatch: pytest.MonkeyPatch, source: Path
) -> None:
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(source), ""))
    page.load_button.click()
    wait_until(lambda: "no recipe" in page.recipe_label.text())

    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    page.recipe_label.setText("kept")
    page.load_button.click()
    assert page.recipe_label.text() == "kept"


def test_the_other_lora_pages_refuse_the_recipe_of_a_resize(
    window: MainWindow, source: Path, tmp_path: Path
) -> None:
    from .lora_merge_helpers import lora_merge_page_of

    real = resized_from(source, tmp_path / "made")
    merge_page = lora_merge_page_of(window)
    merge_page.load_recipe(str(real))

    wait_until(lambda: "not a LoRA merge" in merge_page.recipe_label.text())
    assert "a LoRA resize" in merge_page.recipe_label.text()


# -- output, table and help ---------------------------------------------------------------------


def test_the_output_dialog_never_asks_to_replace(
    page: LoraResizePage, monkeypatch: pytest.MonkeyPatch, out: Path
) -> None:
    seen: dict[str, object] = {}

    def save(*args: object, **kwargs: object) -> tuple[str, str]:
        seen.update(kwargs)
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)

    page.fields.output.browse_button.click()

    assert page.fields.output.path() == str(out)
    assert seen["options"] == QFileDialog.Option.DontConfirmOverwrite


def test_the_table_dialog_asks_for_a_csv_and_never_to_replace(
    window: MainWindow, page: LoraResizePage, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    seen: dict[str, object] = {}

    def save(*args: object, **kwargs: object) -> tuple[str, str]:
        seen["filter"] = args[3]
        seen.update(kwargs)
        return str(tmp_path / "t.csv"), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)

    page.fields.csv.browse_button.click()

    assert page.fields.csv.path() == str(tmp_path / "t.csv")
    assert "*.csv" in str(seen["filter"])
    assert seen["options"] == QFileDialog.Option.DontConfirmOverwrite


def test_every_option_has_a_help_button_with_a_card(
    window: MainWindow, page: LoraResizePage
) -> None:
    window.advanced_check.setChecked(True)
    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    assert {
        f"lora-resize.{name}"
        for name in (
            "lora",
            "rank",
            "rank-method",
            "rank-param",
            "source-blocks",
            "no-te",
            "metadata",
            "format",
            "precision",
            "no-hash",
            "csv",
            "out",
            "check",
        )
    } <= keys
    assert all(button.view().found for button in buttons)


# -- stale answers --------------------------------------------------------------------------------


def test_a_late_hash_of_a_lora_that_was_replaced_is_dropped(
    page: LoraResizePage, source: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    release = threading.Event()

    def slow(path: Path) -> str:
        release.wait(10)
        return "0" * 64

    monkeypatch.setattr("anima_merger.ui.lora_resize_page.sha256_of_file", slow)
    real = resized_from(source, tmp_path / "made")
    page.fields.lora.set_path(str(source))
    settle(page)
    try:
        page.load_recipe(str(real))
        wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
        page.fields.lora.set_path(str(make_lora(source.parent, "o.safetensors", seed=9)))
    finally:
        release.set()
    from anima_merger.ui.background_call import wait_for_calls

    assert wait_for_calls(5000)
    QApplication.processEvents()

    assert not page.fields.lora.warning_label.isVisible()
    assert "different hash" not in page.recipe_label.text()


def test_the_merge_and_bake_pages_refuse_the_recipe_of_a_resize_and_name_it(
    window: MainWindow, source: Path, tmp_path: Path
) -> None:
    from .bake_helpers import bake_page_of
    from .merge_helpers import page_of

    real = resized_from(source, tmp_path / "made")
    merge_page = page_of(window)
    merge_page.load_recipe(str(real))
    wait_until(lambda: "not a checkpoint merge" in merge_page.recipe_label.text())
    bake_page = bake_page_of(window)
    bake_page.load_recipe(str(real))
    wait_until(lambda: "not a bake" in bake_page.recipe_label.text())

    for label in (merge_page.recipe_label, bake_page.recipe_label):
        assert "a LoRA resize" in label.text()
        assert "Open the page that made the file" in label.text()


def test_a_table_file_problem_is_told_in_simple_mode_with_where_the_field_is(
    window: MainWindow, page: LoraResizePage, source: Path, out: Path, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, source, out)
    page.fields.csv.set_path(str(tmp_path / "table.txt"))  # a wrong name, then hide the field
    window.advanced_check.setChecked(False)
    settle(page)

    assert not page.fields.csv.isVisible()
    text = page.todo_label.text()
    assert "must end in .csv" in text and "Table file (CSV)" in text and "Advanced mode" in text
    assert "a table of the modules is written to 'table.txt'" in page.fields.hidden_note.text()
    assert not page.start_button.isEnabled()
    assert page.check_button.isEnabled()  # a check never writes the table


def test_a_changed_field_switches_the_buttons_off_at_once_until_the_form_is_checked(
    page: LoraResizePage, source: Path, out: Path
) -> None:
    fill(page, source, out)
    assert page.start_button.isEnabled()

    page.fields.rank_edit.setText("0")  # no settle: the answer for the old form must not count

    assert not page.start_button.isEnabled() and not page.check_button.isEnabled()
    assert page.is_checking_form()
    assert "being checked" in page.start_button.toolTip()
    settle(page)
    assert "1 to 4096" in page.todo_label.text() and not page.start_button.isEnabled()


def test_a_generation_below_the_file_says_where_the_field_is_in_simple_mode(
    window: MainWindow, page: LoraResizePage, tmp_path: Path, out: Path
) -> None:
    window.advanced_check.setChecked(True)
    (tmp_path / "big").mkdir()
    big = make_lora(tmp_path / "big", "big.safetensors", blocks=40)
    page.fields.lora.set_path(str(big))
    page.fields.rank_edit.setText("2")
    page.fields.output.set_path(str(out))
    page.fields.source_combo.select("28")
    window.advanced_check.setChecked(False)
    settle(page)

    text = page.todo_label.text()
    assert "Made for" in text and "Advanced mode" in text
