"""The Extract LoRA page in the real window: modes, validation, check, start, table, recipe, help,
and the Italian window."""

from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from anima_merger.cli_op_format import written_line
from anima_merger.core.lora_rank_rules import RankMethod
from anima_merger.i18n import set_language
from anima_merger.ui.lora_extract_page import LoraExtractPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.recipe_dialog import RecipeDialog
from anima_merger.ui.widgets.help_card import HelpButton
from tests.synthetic import write_checkpoint
from tests.unit.lora_extract_helpers import extract, fixed, rule
from tests.unit.lora_merge_helpers import make_lora

from .conftest import MakeWindow
from .helpers import wait_until
from .lora_extract_helpers import fill, lora_extract_page_of, make_pair, settle
from .merge_helpers import FakeMerge

ENERGY = "Energy kept: 17.4% overall (the share of the squared size of the difference)"


@pytest.fixture
def page(window: MainWindow) -> LoraExtractPage:
    return lora_extract_page_of(window)


@pytest.fixture
def models(tmp_path: Path) -> tuple[Path, Path]:
    return make_pair(tmp_path / "models")


@pytest.fixture
def out(tmp_path: Path) -> Path:
    return tmp_path / "diff.safetensors"


def expected(models: tuple[Path, Path], out: Path, *extra: str) -> tuple[str, ...]:
    return (
        "extract",
        f"--base={models[0]}",
        f"--tuned={models[1]}",
        f"--out={out}",
        *extra,
    )


def run(page: LoraExtractPage, fake: FakeMerge, button: str, count: int) -> None:
    getattr(page, f"{button}_button").click()
    wait_until(lambda: len(fake.calls) == count and not page.tracker.is_busy())


# -- modes -------------------------------------------------------------------------------------


ADVANCED = (
    "method_combo",
    "param_edit",
    "adaln_check",
    "llm_adapter_check",
    "format_combo",
    "precision_combo",
    "no_hash_check",
    "csv",
)


def test_simple_mode_shows_the_two_checkpoints_the_rank_and_the_output(
    page: LoraExtractPage,
) -> None:
    fields = page.fields

    for shown in (fields.base, fields.tuned, fields.rank_edit, fields.output):
        assert shown.isVisible()
    assert fields.order_words_label.isVisible()
    assert "Two swapped checkpoints give the opposite LoRA" in fields.order_words_label.text()
    for name in ADVANCED:
        assert not getattr(fields, name).isVisible(), name


def test_advanced_mode_shows_everything(window: MainWindow, page: LoraExtractPage) -> None:
    window.advanced_check.setChecked(True)
    QApplication.processEvents()

    for name in ADVANCED:
        assert getattr(page.fields, name).isVisible(), name
    window.advanced_check.setChecked(False)
    assert not page.fields.csv.isVisible()


def test_the_two_whole_spectrum_methods_are_switched_off_with_the_reason(
    window: MainWindow, page: LoraExtractPage
) -> None:
    window.advanced_check.setChecked(True)
    combo = page.fields.method_combo

    off = dict(combo.switched_off())

    assert combo.enabled_values() == ["fixed", "sv_ratio", "sv_fro"]
    assert set(off) == {"sv_cumulative", "sv_knee"}
    assert all("Resize LoRA page" in reason for reason in off.values())


def test_the_number_and_the_words_of_the_rank_follow_the_method(
    window: MainWindow, page: LoraExtractPage
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    assert not fields.param_edit.isEnabled()
    assert "if you leave it empty, 32" in fields.rank_words_label.text()
    assert fields.rank_edit.placeholderText() == "Optional, 32 if empty"

    fields.method_combo.select("sv_fro")

    assert fields.param_edit.isEnabled()
    assert "so raise it (for example 128)" in fields.rank_words_label.text()
    fields.method_combo.select("fixed")
    fields.param_edit.setText("2")
    assert fields.current_form().rank_param == "2"  # the value stays as it was


def test_hidden_values_are_noted_in_simple_mode_and_kept(
    window: MainWindow, page: LoraExtractPage, tmp_path: Path
) -> None:
    window.advanced_check.setChecked(True)
    fields = page.fields
    fields.adaln_check.setChecked(True)
    fields.precision_combo.select("fp16")
    fields.csv.set_path(str(tmp_path / "t.csv"))

    window.advanced_check.setChecked(False)

    note = fields.hidden_note.text()
    assert fields.hidden_note.isVisible()
    assert "the adaLN modules are extracted too" in note and "output precision fp16" in note
    assert "a table of the modules is written to 't.csv'" in note
    window.advanced_check.setChecked(True)
    assert fields.current_form().adaln and not fields.hidden_note.isVisible()


# -- validation --------------------------------------------------------------------------------


def test_a_new_page_says_what_is_missing_and_cannot_run(page: LoraExtractPage) -> None:
    settle(page)
    text = page.todo_label.text()

    assert "Choose the base checkpoint" in text and "Choose the tuned checkpoint" in text
    assert "Choose where" in text
    assert not page.check_button.isEnabled() and not page.start_button.isEnabled()


def test_a_good_form_can_run(page: LoraExtractPage, models: tuple[Path, Path], out: Path) -> None:
    fill(page, *models, out)

    assert page.todo_label.text() == ""
    assert page.check_button.isEnabled() and page.start_button.isEnabled()


def test_a_lora_in_a_checkpoint_field_is_refused(
    page: LoraExtractPage, models: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    lora = make_lora(tmp_path, "style.safetensors", rank=2, seed=1)

    fill(page, models[0], lora, out)

    assert not page.start_button.isEnabled()
    assert "LoRA" in page.fields.tuned.summary_label.text()


def test_the_same_checkpoint_twice_is_told(
    page: LoraExtractPage, models: tuple[Path, Path], out: Path
) -> None:
    fill(page, models[0], models[0], out)

    assert "the same file, so their difference is zero" in page.todo_label.text()
    assert not page.start_button.isEnabled()


def test_two_generations_are_told(
    page: LoraExtractPage, models: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    forty = write_checkpoint(tmp_path / "forty.safetensors", blocks=40)

    fill(page, models[0], forty, out)

    assert "has 40 blocks and the base checkpoint 28" in page.todo_label.text()


def test_a_rank_rule_without_its_number_is_told(
    window: MainWindow, page: LoraExtractPage, models: tuple[Path, Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, *models, out)

    page.fields.method_combo.select("sv_fro")
    settle(page)

    assert "needs a number" in page.todo_label.text() and not page.start_button.isEnabled()


# -- check and start ---------------------------------------------------------------------------


def test_check_runs_extract_check_and_says_the_energy_comes_with_start(
    page: LoraExtractPage, fake: FakeMerge, models: tuple[Path, Path], out: Path
) -> None:
    fake.check_lines = ["Candidate modules: 280", "Check passed: 0 errors."]
    fill(page, *models, out)

    run(page, fake, "check", 1)

    assert fake.calls[0].args == expected(models, out, "--check")
    headline = page.check_headline_label.text()
    assert "Only the headers were read" in headline and "No LoRA was written" in headline
    assert page.check_view.toPlainText() == "Candidate modules: 280\nCheck passed: 0 errors."
    assert not out.exists()
    assert "no weight is read" in page._run_buttons[0].ready_tip


def test_a_check_leaves_the_table_out_and_start_sends_it_and_shows_the_energy(
    window: MainWindow,
    page: LoraExtractPage,
    fake: FakeMerge,
    models: tuple[Path, Path],
    out: Path,
    tmp_path: Path,
) -> None:
    window.advanced_check.setChecked(True)
    table = tmp_path / "t.csv"
    fill(page, *models, out)
    page.fields.csv.set_path(str(table))
    settle(page)
    fake.merge_lines = [written_line(out, 10), ENERGY]

    run(page, fake, "check", 1)
    run(page, fake, "start", 2)

    assert fake.calls[0].args == expected(models, out, "--check")
    assert fake.calls[1].args == expected(models, out, f"--csv={table}")
    result = page.result_label.text()
    assert result.startswith(f"The LoRA extraction finished. File written: {out}.")
    assert "Energy kept: 17.4% of the difference" in result
    assert page.show_recipe_button.isVisible()


def test_the_advanced_options_reach_the_command(
    window: MainWindow, page: LoraExtractPage, fake: FakeMerge, models: tuple[Path, Path], out: Path
) -> None:
    window.advanced_check.setChecked(True)
    fill(page, *models, out, rank="128")
    fields = page.fields
    fields.method_combo.select("sv_ratio")
    fields.param_edit.setText("4")
    fields.adaln_check.setChecked(True)
    fields.llm_adapter_check.setChecked(True)
    fields.format_combo.select("peft")
    fields.precision_combo.select("bf16")
    fields.no_hash_check.setChecked(True)
    settle(page)

    run(page, fake, "start", 1)

    assert fake.calls[0].args == expected(
        models,
        out,
        "--rank=128",
        "--rank-method=sv_ratio",
        "--rank-param=4.0",
        "--include=adaln,llm_adapter",
        "--format=peft",
        "--precision=bf16",
        "--no-hash",
    )
    assert page.command_view.text().startswith("anima-merger extract ")


def test_a_failed_extraction_says_what_to_do(
    page: LoraExtractPage, fake: FakeMerge, models: tuple[Path, Path], out: Path
) -> None:
    fake.exit_code = 1
    fill(page, *models, out)

    run(page, fake, "start", 1)

    assert page.result_label.text().startswith("The LoRA extraction failed")
    assert not page.show_recipe_button.isVisible()


def test_the_recipe_of_the_written_file_can_be_shown(
    page: LoraExtractPage, fake: FakeMerge, models: tuple[Path, Path], out: Path, tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    fake.produce = extract(made, *models, fixed(2))[1]
    fill(page, *models, out)

    run(page, fake, "start", 1)
    page.show_recipe_button.click()
    wait_until(lambda: page.recipe_dialog is not None)

    dialog = page.recipe_dialog
    assert isinstance(dialog, RecipeDialog)
    assert "base.safetensors" in dialog.view.text()
    dialog.close()


# -- recipe load --------------------------------------------------------------------------------


def test_a_recipe_fills_the_form_and_keeps_the_output_and_the_table(
    window: MainWindow, page: LoraExtractPage, models: tuple[Path, Path], tmp_path: Path
) -> None:
    made = tmp_path / "made"
    made.mkdir()
    real = extract(made, *models, rule(RankMethod.SV_FRO, 0.9, 8), file_format="peft")[1]
    window.advanced_check.setChecked(True)
    page.fields.base.set_path(str(models[0]))  # the folder where the files are looked for first
    page.fields.output.set_path("/kept/out.safetensors")
    page.fields.csv.set_path("/kept/t.csv")
    settle(page)

    page.load_recipe(str(real))
    wait_until(lambda: "Loaded the recipe" in page.recipe_label.text())
    settle(page)

    form = page.fields.current_form()
    assert (form.base, form.tuned) == (str(models[0]), str(models[1]))
    assert (form.rank, form.rank_method, form.rank_param) == ("8", "sv_fro", "0.9")
    assert form.file_format == "peft" and form.out == "/kept/out.safetensors"
    assert form.csv == "/kept/t.csv"
    assert page.fields.param_edit.isEnabled()


def test_the_recipe_of_another_operation_is_refused_and_the_bake_page_refuses_this_one(
    window: MainWindow, page: LoraExtractPage, models: tuple[Path, Path], tmp_path: Path
) -> None:
    from tests.unit.lora_resize_helpers import fixed as resize_fixed
    from tests.unit.lora_resize_helpers import resize

    from .bake_helpers import bake_page_of

    lora = make_lora(tmp_path, "style.safetensors", rank=4, seed=2)
    made = tmp_path / "made"
    made.mkdir()
    resized = resize(made, lora, resize_fixed(2))[1]
    extracted = extract(made, *models, fixed(2), name="diff.safetensors")[1]

    page.load_recipe(str(resized))
    wait_until(lambda: "not a LoRA extraction" in page.recipe_label.text())
    bake = bake_page_of(window)
    bake.load_recipe(str(extracted))
    wait_until(lambda: "is not a bake" in bake.recipe_label.text())

    assert "a LoRA extraction" in bake.recipe_label.text()


# -- help ----------------------------------------------------------------------------------------


def test_every_option_has_a_help_button_with_a_card(
    window: MainWindow, page: LoraExtractPage
) -> None:
    window.advanced_check.setChecked(True)
    buttons = page.findChildren(HelpButton)

    keys = {button._key for button in buttons}
    assert {
        f"extract.{name}"
        for name in (
            "base",
            "tuned",
            "limit.order",
            "rank",
            "limit.not-a-lora",
            "rank-method",
            "rank-param",
            "include",
            "format",
            "precision",
            "no-hash",
            "csv",
            "out",
            "check",
        )
    } <= keys
    assert all(button.view().found for button in buttons)


# -- the Italian window ------------------------------------------------------------------------


def test_the_page_in_italian_has_italian_texts_and_sends_the_same_arguments(
    make_window: MakeWindow, models: tuple[Path, Path], out: Path
) -> None:
    calls = []
    for language in ("en", "it"):
        set_language(language)
        fake = FakeMerge()
        window = make_window(fake)
        window.show()
        page = lora_extract_page_of(window)
        fill(page, *models, out)
        run(page, fake, "check", 1)
        calls.append(fake.calls[0].args)
        if language == "it":
            assert page.check_button.text() == "Controlla"
            assert page.fields.order_words_label.text().startswith(
                "La LoRA è il checkpoint addestrato meno la base"
            )
            assert page.check_headline_label.text().startswith("Il controllo è riuscito.")
        window.close()

    assert calls[0] == calls[1]


# -- a path typed with ~ -----------------------------------------------------------------------


def test_a_path_typed_with_a_tilde_is_the_home_folder(
    page: LoraExtractPage,
    fake: FakeMerge,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    models = make_pair(tmp_path / "models")
    out = tmp_path / "diff.safetensors"
    fields = page.fields

    for picker, text in (
        (fields.base.picker, "~/models/base.safetensors"),
        (fields.tuned.picker, "~/models/tuned.safetensors"),
        (fields.output, "~/diff.safetensors"),
    ):
        picker.edit.setText(text)
        picker.edit.editingFinished.emit()
    settle(page)

    assert fields.output.edit.text() == str(out)  # the field shows what the command gets
    assert fields.base.picker.edit.text() == str(models[0])
    assert page.todo_label.text() == "" and fields.base.block_count() == 28
    run(page, fake, "check", 1)
    assert fake.calls[0].args == expected(models, out, "--check")


def test_a_path_with_a_tilde_given_by_the_code_is_the_home_folder_too(
    page: LoraExtractPage, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    models = make_pair(tmp_path / "models")

    page.fields.base.set_path("~/models/base.safetensors")
    page.fields.output.set_path("~/diff.safetensors")
    settle(page)

    assert page.fields.base.path() == str(models[0])
    assert page.fields.base.picker.edit.text() == str(models[0])
    assert page.fields.base.block_count() == 28
    assert page.fields.output.edit.text() == str(tmp_path / "diff.safetensors")


def test_a_table_that_already_exists_stops_start_but_not_check(
    window: MainWindow,
    page: LoraExtractPage,
    fake: FakeMerge,
    models: tuple[Path, Path],
    out: Path,
    tmp_path: Path,
) -> None:
    """The table of the last Start is there: Check, which never writes it, can be repeated."""
    window.advanced_check.setChecked(True)
    table = tmp_path / "t.csv"
    table.write_text("x")
    fill(page, *models, out)
    page.fields.csv.set_path(str(table))
    settle(page)

    assert "already exists" in page.todo_label.text()
    assert not page.start_button.isEnabled()
    assert page.check_button.isEnabled()
    run(page, fake, "check", 1)
    assert fake.calls[0].args == expected(models, out, "--check")
