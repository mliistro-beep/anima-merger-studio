"""The Convert page in the real window: what each file allows, validation, start, modes, help."""

import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from anima_merger.core.inspect import FileReport, inspect_file
from anima_merger.core.remap_stamp import FROM_KEY, TO_KEY
from anima_merger.jobs.events import FindingEvent
from anima_merger.jobs.spec import equivalent_command
from anima_merger.ui.background_call import wait_for_calls
from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets import model_picker as picker_module
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.convert_form import ConvertOperation
from anima_merger.viewmodel.model_summary import FileFacts
from tests.synthetic import write_lora

from .convert_helpers import choose, convert_page_of, fill, make_files, remapped, settle
from .helpers import wait_until
from .merge_helpers import FakeMerge

PRECISION = ConvertOperation.PRECISION
FORMAT = ConvertOperation.LORA_FORMAT
PREFIX = ConvertOperation.PREFIX
REMAP = ConvertOperation.REMAP


@pytest.fixture
def page(window: MainWindow) -> ConvertPage:
    return convert_page_of(window)


@pytest.fixture
def files(tmp_path: Path) -> dict[str, Path]:
    return make_files(tmp_path / "models")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "converted.safetensors"


# -- what each kind of file allows ------------------------------------------------------------


def test_a_new_page_offers_everything_and_says_what_is_missing(page: ConvertPage) -> None:
    settle(page)

    assert page.fields.operation_combo.enabled_values() == [
        "precision",
        "format",
        "prefix",
        "remap",
    ]
    assert "Choose the file to work on" in page.todo_label.text()
    assert "Choose where" in page.todo_label.text()
    assert not page.start_button.isEnabled() and page.start_button.toolTip()
    assert page.fields.facts() is None


def test_a_checkpoint_may_change_precision_and_prefix_only(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["ckpt"], out)
    combo = page.fields.operation_combo

    assert combo.enabled_values() == ["precision", "prefix"]
    tips = dict(combo.switched_off())
    assert tips["Change the LoRA format"].startswith("Changing the format is only for LoRA")
    assert "Merge page" in tips["Remap a LoRA to a larger generation"]
    note = page.fields.reasons_label.text()
    assert note.startswith("Not available for this file:") and "Merge page" in note
    assert page.fields.facts() == FileFacts(False, 28, "net.", ("BF16",))


def test_a_lora_may_change_precision_format_and_remap_not_the_prefix(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["kohya"], out)

    assert page.fields.operation_combo.enabled_values() == ["precision", "format", "remap"]
    assert dict(page.fields.operation_combo.switched_off()) == {
        "Change the key prefix": "The key prefix is about checkpoints, and this file is a "
        "LoRA. Choose another operation."
    }


def test_the_values_the_file_has_are_off_and_nothing_is_chosen_for_the_user(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fields = page.fields
    fill(page, files["ckpt"], out, precision="bf16")
    assert fields.precision_combo.enabled_values() == ["fp32", "fp16", "fp8"]
    assert fields.precision_combo.value() == "bf16"  # the file is bf16: kept, greyed, reported
    assert "already stored in bf16" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    assert fields.prefix_combo.enabled_values() == ["model.diffusion_model."]

    choose(page, PREFIX)
    assert fields.prefix_combo.value() == "net."  # the default, and the file's own: not changed
    assert "already uses the prefix net." in page.todo_label.text()
    assert page.todo_label.text().startswith("Before you can start:\n")
    assert not page.start_button.isEnabled()
    fill(page, files["ckpt-aesthetic"], out)
    assert fields.prefix_combo.enabled_values() == ["net."]
    assert page.todo_label.text() == ""
    fields.prefix_combo.select("model.diffusion_model.")  # now it is the file's own
    settle(page)
    assert "already uses the prefix model.diffusion_model." in page.todo_label.text()

    fill(page, files["kohya"], out)
    assert fields.precision_combo.enabled_values() == ["fp32", "bf16", "fp16"]
    assert fields.format_combo.enabled_values() == ["peft"]
    fill(page, files["peft"], out)
    choose(page, FORMAT)
    assert fields.format_combo.enabled_values() == ["kohya"]
    assert fields.format_combo.value() == "peft"
    assert "already in the peft format" in page.todo_label.text()
    assert not page.start_button.isEnabled()


def test_a_lora_with_a_text_encoder_part_cannot_go_to_peft(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["kohya-te"], out)

    assert page.fields.operation_combo.enabled_values() == ["precision", "remap"]
    reason = dict(page.fields.operation_combo.switched_off())["Change the LoRA format"]
    assert "text encoder part" in reason and "already in the kohya format" in reason
    choose(page, FORMAT)  # the operation is off, a way round the page is still refused
    assert "No format is left to convert to" in page.todo_label.text()
    assert not page.start_button.isEnabled()


def test_remap_targets_follow_the_file_and_the_made_for_generation(
    window: MainWindow, page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fields = page.fields
    fill(page, files["kohya"], out)
    choose(page, REMAP)
    assert fields.blocks_combo.enabled_values() == ["40", "52"]

    window.advanced_check.setChecked(True)
    fields.source_combo.select("40")
    settle(page)
    assert fields.blocks_combo.enabled_values() == ["52"]
    assert fields.blocks_combo.value() == "40"  # kept, and reported
    assert "40 blocks is not larger" in page.todo_label.text()
    fields.blocks_combo.select("52")
    settle(page)
    assert page.todo_label.text() == "" and page.start_button.isEnabled()

    fill(page, files["lora40"], out)  # "Made for 40" stays; 28 is not allowed for this file
    assert fields.source_combo.enabled_values() == ["", "40", "52"]
    assert fields.source_combo.value() == "40" and page.todo_label.text() == ""
    fields.source_combo.select("28")
    settle(page)
    assert "cannot be made for 28" in page.todo_label.text()
    assert not page.start_button.isEnabled()

    fill(page, files["lora52"], out)
    assert fields.operation_combo.enabled_values() == ["precision", "format"]
    assert (
        "largest generation"
        in dict(fields.operation_combo.switched_off())["Remap a LoRA to a larger generation"]
    )
    assert "largest generation" in page.todo_label.text()


def test_a_remapped_lora_goes_only_to_a_generation_larger_than_its_stamp(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    stamped = remapped(files["kohya"], 40, "stamped.safetensors")  # made by the real remap
    fill(page, stamped, out)
    choose(page, REMAP)

    facts = page.fields.facts()
    assert facts is not None and facts.remap_stamp_to == 40
    assert "already remapped to 40 blocks by this app" in page.fields.file.summary_label.text()
    assert page.fields.blocks_combo.enabled_values() == ["52"]
    assert page.fields.blocks_combo.value() == "40"  # kept, and reported
    assert "the generation this LoRA was already remapped to" in page.todo_label.text()
    page.fields.blocks_combo.select("52")
    settle(page)
    assert page.todo_label.text() == "" and page.start_button.isEnabled()


def test_a_stamp_above_what_the_blocks_need_decides_the_source_unless_the_user_says_so(
    window: MainWindow, page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    stamped = write_lora(
        files["kohya"].parent / "high.safetensors",
        blocks=28,
        fmt="kohya",
        metadata={FROM_KEY: "28", TO_KEY: "40"},
    )
    window.advanced_check.setChecked(True)
    fill(page, stamped, out)
    choose(page, REMAP)

    assert page.fields.facts() == FileFacts(
        True, 28, lora_format="kohya", remap_stamp_to=40, dit_modules=280
    )
    assert page.fields.blocks_combo.enabled_values() == ["52"]
    assert 'set "Made for" in Advanced mode' in page.todo_label.text()
    page.fields.source_combo.select("28")  # the user knows better: the stamp is only a default
    settle(page)
    assert page.fields.blocks_combo.enabled_values() == ["40", "52"]
    assert page.todo_label.text() == "" and page.start_button.isEnabled()


# -- validation -------------------------------------------------------------------------------


def test_a_good_form_can_run(page: ConvertPage, files: dict[str, Path], out: Path) -> None:
    fill(page, files["ckpt"], out)

    assert page.todo_label.text() == ""
    assert page.start_button.isEnabled()


def test_an_operation_forced_on_the_wrong_kind_of_file_is_told(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["ckpt"], out)

    choose(page, FORMAT)
    assert "only for LoRA files" in page.todo_label.text()
    choose(page, REMAP)
    assert "not remapped on its own" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    fill(page, files["kohya"], out)
    choose(page, PREFIX)
    assert "key prefix is about checkpoints" in page.todo_label.text()
    choose(page, PRECISION)
    assert page.todo_label.text() == "" and page.start_button.isEnabled()


def test_a_choice_the_new_file_cannot_take_stays_and_is_reported(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["ckpt"], out, precision="fp8")
    assert page.todo_label.text() == "" and page.start_button.isEnabled()

    fill(page, files["kohya"], out, precision="fp8")

    assert page.fields.precision_combo.value() == "fp8"
    assert "fp8 is only for checkpoints" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    assert "fp8: fp8 is only for checkpoints" in page.fields.reasons_label.text()
    page.fields.precision_combo.select("fp16")
    settle(page)
    assert page.todo_label.text() == "" and page.start_button.isEnabled()


def test_a_value_of_an_operation_that_is_not_chosen_does_not_block_start(
    window: MainWindow, page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, files["lora40"], out)
    choose(page, REMAP)
    page.fields.source_combo.select("40")
    page.fields.blocks_combo.select("52")
    fill(page, files["ckpt"], out)  # "Made for 40" and "52" are kept for the new file
    assert page.fields.source_combo.value() == "40" and page.fields.blocks_combo.value() == "52"
    assert "not remapped on its own" in page.todo_label.text()  # the chosen operation is remap
    choose(page, PRECISION)

    assert page.todo_label.text() == "" and page.start_button.isEnabled()
    assert page.fields.source_combo.value() == "40"
    window.advanced_check.setChecked(False)
    assert not page.fields.hidden_note.isVisible()  # not used by a precision change


def test_a_file_that_is_not_a_model_and_an_existing_output_are_told(
    page: ConvertPage, files: dict[str, Path], out: Path, tmp_path: Path
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("x")
    page.fields.file.set_path(str(notes))
    settle(page)
    assert (
        "File: " in page.todo_label.text()
        and "is not a .safetensors file" in page.todo_label.text()
    )

    out.write_bytes(b"x")
    fill(page, files["ckpt"], out)
    assert "already exists" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    fill(page, files["ckpt"], files["ckpt"])
    assert "output file cannot be used" in page.todo_label.text()


def test_a_file_of_the_wrong_kind_for_the_app_says_so(page: ConvertPage, tmp_path: Path) -> None:
    from tests.st_files import write_raw

    bad = write_raw(tmp_path / "bad.safetensors", b"not a header")
    page.fields.file.set_path(str(bad))
    settle(page)

    assert page.fields.facts() is None
    assert "cannot be used yet" in page.todo_label.text()
    assert not page.start_button.isEnabled()


# -- start ------------------------------------------------------------------------------------


def test_start_for_a_precision_queues_convert_and_shows_the_command(
    page: ConvertPage, fake: FakeMerge, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["ckpt"], out)
    page.fields.precision_combo.select("fp16")
    settle(page)
    args = ("convert", f"--out={out}", "--precision=fp16", "--", str(files["ckpt"]))
    fake.merge_lines = [f"Written: {out} (1.0 MB)", "warning: 3 values became zero"]
    fake.findings = [
        FindingEvent(
            level="warning", code="precision_zeroed", reliability="certain", message="3 zero"
        )
    ]

    page.start_button.click()
    assert page.command_view.text() == equivalent_command(args)
    assert "queued" in page.result_label.text()
    wait_until(lambda: "File written" in page.result_label.text())

    assert [call.args for call in fake.calls] == [args]
    assert page.result_label.text() == f"The precision change finished. File written: {out}"
    assert (
        page.details_view.isVisible() and "3 values became zero" in page.details_view.toPlainText()
    )
    assert [row.card_key for row in page.finding_list.rows()] == ["checks.warning.precision-zeroed"]
    assert page.command_view.copy_button.isEnabled()
    page.command_view.copy_button.click()
    assert QApplication.clipboard().text() == page.command_view.text()


def test_start_for_each_other_operation_makes_the_exact_arguments(
    window: MainWindow, page: ConvertPage, fake: FakeMerge, files: dict[str, Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, files["kohya"], out)
    choose(page, FORMAT)
    page.start_button.click()
    wait_until(lambda: page.start_button.isEnabled() and len(fake.calls) == 1)
    out.unlink()
    choose(page, REMAP)
    page.fields.blocks_combo.select("52")
    page.fields.source_combo.select("28")
    settle(page)
    page.start_button.click()
    wait_until(lambda: page.start_button.isEnabled() and len(fake.calls) == 2)
    out.unlink()
    fill(page, files["ckpt"], out)
    choose(page, PREFIX)
    page.fields.prefix_combo.select("model.diffusion_model.")
    settle(page)
    page.start_button.click()
    wait_until(lambda: len(fake.calls) == 3)

    assert [call.args for call in fake.calls] == [
        ("convert", f"--out={out}", "--format=peft", "--", str(files["kohya"])),
        ("remap", f"--out={out}", "--blocks=52", "--source-blocks=28", "--", str(files["kohya"])),
        (
            "convert",
            f"--out={out}",
            "--prefix=model.diffusion_model.",
            "--",
            str(files["ckpt"]),
        ),
    ]
    assert [job.label for job in window.worker.queue.snapshots()] == [
        "Convert kohya.safetensors to the peft format",
        "Remap kohya.safetensors to 52 blocks",
        "Change the key prefix of ckpt.safetensors to model.diffusion_model.",
    ]


def test_remap_with_the_automatic_source_leaves_the_option_out(
    page: ConvertPage, fake: FakeMerge, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["kohya"], out)
    choose(page, REMAP)

    page.start_button.click()
    wait_until(lambda: bool(fake.calls))

    assert fake.calls[0].args == (
        "remap",
        f"--out={out}",
        "--blocks=40",
        "--",
        str(files["kohya"]),
    )


def test_the_buttons_wait_while_a_job_runs(
    page: ConvertPage, fake: FakeMerge, files: dict[str, Path], out: Path
) -> None:
    fake.gate.clear()
    fill(page, files["ckpt"], out)
    try:
        page.start_button.click()
        assert not page.start_button.isEnabled()
        assert "still running" in page.start_button.toolTip()
    finally:
        fake.gate.set()
    wait_until(lambda: page.start_button.isEnabled())


def test_a_failed_job_says_what_to_do_and_a_closed_worker_is_told(
    window: MainWindow, page: ConvertPage, fake: FakeMerge, files: dict[str, Path], out: Path
) -> None:
    fake.exit_code = 1
    fill(page, files["ckpt"], out)

    page.start_button.click()
    wait_until(lambda: "failed" in page.result_label.text())

    assert "Queue page" in page.result_label.text()
    assert page.details_view.isVisible() and "boom" in page.details_view.toPlainText()
    window.worker.shutdown()
    page.start_button.click()
    assert "closing" in page.result_label.text()


def test_a_file_the_job_did_not_leave_is_not_claimed(
    page: ConvertPage, fake: FakeMerge, files: dict[str, Path], out: Path
) -> None:
    fake.merge_lines = [f"Written: {out} (1.0 MB)"]
    fill(page, files["ckpt"], out)
    original = fake._write
    fake._write = lambda spec: None  # type: ignore[method-assign]

    page.start_button.click()
    wait_until(lambda: "finished" in page.result_label.text())

    assert "Look at the log in the Queue page" in page.result_label.text()
    fake._write = original  # type: ignore[method-assign]


# -- the file is read in the background ------------------------------------------------------


def test_start_waits_while_the_file_is_read_and_a_stale_answer_is_dropped(
    page: ConvertPage, files: dict[str, Path], out: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    started: list[str] = []
    real = inspect_file

    def slow(given: str | Path) -> FileReport:
        started.append(str(given))
        if str(given) == str(files["kohya"]):
            release.wait(10)
        return real(given)

    monkeypatch.setattr(picker_module, "inspect_file", slow)
    page.fields.output.set_path(str(out))
    page.fields.precision_combo.select("fp16")
    try:
        page.fields.file.set_path(str(files["kohya"]))
        wait_until(lambda: bool(started))
        assert not page.start_button.isEnabled()
        assert page.fields.file.facts() is None
        page.fields.file.set_path(str(files["ckpt"]))  # another file while the first is read
        wait_until(lambda: len(started) == 2)
    finally:
        release.set()
    assert wait_for_calls(5000)
    settle(page)

    facts = page.fields.facts()
    assert facts is not None and not facts.is_lora
    assert page.fields.operation_combo.enabled_values() == ["precision", "prefix"]
    assert page.start_button.isEnabled()


def test_typing_in_the_file_field_forgets_the_facts_at_once(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["ckpt"], out)
    assert page.fields.facts() is not None

    page.fields.file.picker.edit.setText(str(files["ckpt"]) + "x")

    assert page.fields.facts() is None
    assert not page.start_button.isEnabled()
    assert page.fields.operation_combo.enabled_values() == [
        "precision",
        "format",
        "prefix",
        "remap",
    ]


# -- modes ------------------------------------------------------------------------------------


def test_simple_mode_shows_the_row_of_the_operation_only(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fields = page.fields
    fill(page, files["kohya"], out)
    rows = {
        PRECISION: fields.precision_combo,
        FORMAT: fields.format_combo,
        PREFIX: fields.prefix_combo,
        REMAP: fields.blocks_combo,
    }

    for operation, shown in rows.items():
        choose(page, operation)
        assert [combo.isVisible() for combo in rows.values()] == [
            combo is shown for combo in rows.values()
        ]
        assert fields.file.isVisible() and fields.operation_combo.isVisible()
        assert fields.output.isVisible() and not fields.source_combo.isVisible()


def test_advanced_mode_shows_the_made_for_generation_of_a_remap_only(
    window: MainWindow, page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["kohya"], out)
    window.advanced_check.setChecked(True)
    assert not page.fields.source_combo.isVisible()
    choose(page, REMAP)

    assert page.fields.source_combo.isVisible()
    choose(page, PRECISION)
    assert not page.fields.source_combo.isVisible()


def test_a_hidden_made_for_generation_is_noted_in_simple_mode_and_kept(
    window: MainWindow, page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["kohya"], out)
    window.advanced_check.setChecked(True)
    choose(page, REMAP)
    page.fields.source_combo.select("28")
    window.advanced_check.setChecked(False)

    assert page.fields.hidden_note.isVisible()
    assert "taken as made for 28 blocks" in page.fields.hidden_note.text()
    assert page.fields.current_form().source_blocks == "28"
    choose(page, PRECISION)  # the value is kept, but it no longer reaches the command
    assert not page.fields.hidden_note.isVisible()
    window.advanced_check.setChecked(True)
    assert not page.fields.hidden_note.isVisible()


def test_switching_the_operation_keeps_the_values_of_the_others(
    page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    fill(page, files["kohya"], out)
    page.fields.precision_combo.select("fp16")
    choose(page, REMAP)
    page.fields.blocks_combo.select("52")
    choose(page, FORMAT)
    choose(page, PRECISION)
    choose(page, REMAP)

    form = page.fields.current_form()

    assert (form.precision, form.target_blocks, form.operation) == ("fp16", "52", REMAP)


# -- help and output --------------------------------------------------------------------------


def test_every_row_has_a_help_button_with_a_card_that_follows_the_operation(
    window: MainWindow, page: ConvertPage, files: dict[str, Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, files["kohya"], out)

    keys = {button.key() for button in page.findChildren(HelpButton)}
    assert {
        "convert.file",
        "convert.limit.operation",
        "convert.precision",
        "convert.format",
        "convert.prefix",
        "remap.blocks",
        "remap.source-blocks",
        "convert.out",
    } <= keys
    choose(page, REMAP)
    keys = {button.key() for button in page.findChildren(HelpButton)}
    assert {"remap.file", "remap.out"} <= keys and not {"convert.file", "convert.out"} & keys
    assert all(button.view().found for button in page.findChildren(HelpButton))
    choose(page, PRECISION)
    assert {"convert.file", "convert.out"} <= {b.key() for b in page.findChildren(HelpButton)}


def test_the_output_dialog_never_asks_to_replace(
    page: ConvertPage, monkeypatch: pytest.MonkeyPatch, out: Path
) -> None:
    seen: dict[str, object] = {}

    def save(*args: object, **kwargs: object) -> tuple[str, str]:
        seen.update(kwargs)
        return str(out), ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", save)

    page.fields.output.browse_button.click()

    assert page.fields.output.path() == str(out)
    assert seen["options"] == QFileDialog.Option.DontConfirmOverwrite
