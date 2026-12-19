"""The Preview page, Image mode: the form, Check, Start, the image and what is remembered."""

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings, QUrl
from pytestqt.qtbot import QtBot

from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.preview_page import MEMORY_KEY
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.bake_form import BakeLoraRow
from anima_merger.viewmodel.modes import UiMode
from anima_merger.viewmodel.preview_form import MAX_PAGE_LORAS
from anima_merger.viewmodel.preview_ready import Readiness
from tests.unit import safety_helpers
from tests.unit.bake_helpers import make_lora

from .conftest import MakeWindow
from .helpers import wait_until
from .preview_helpers import (
    fill,
    generate_child,
    make_files,
    make_trigger_lora,
    out_of,
    preview_page_of,
    settle,
    wait_job,
)


def args_of(window: MainWindow) -> tuple[str, ...]:
    return window.worker.queue.snapshots()[-1].args


def test_the_page_says_what_is_missing_and_opens_the_runtime_window(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    settle(page)

    assert page.ready_box.isVisible()
    assert "runtime" in page.ready_label.text() and "Runtime and models" in page.ready_label.text()
    page.runtime_button.click()
    assert window.runtime_dialog is not None and window.runtime_dialog.isVisible()


def test_a_ready_runtime_shows_no_warning(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    page._read = lambda: Readiness(runtime_missing=False, models_missing=())
    page.refresh_readiness()
    settle(page)

    assert not page.ready_box.isVisible()


def test_the_trigger_words_of_a_lora_are_proposed_and_go_before_the_prompt(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)

    fill(page, checkpoint, "1girl, smile", [lora])

    (row,) = page.fields.lora_list.row_widgets()
    assert row.triggers_edit.text() == "acl"
    assert page.fields.sent_view.toPlainText() == "acl, 1girl, smile"
    assert page.start_button.isEnabled()


def test_a_trigger_written_by_hand_is_not_replaced(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    page = preview_page_of(window)
    page.fields.checkpoint.set_path(str(checkpoint))
    page.fields.prompt_edit.setPlainText("x")
    page.fields.lora_list.set_rows([BakeLoraRow(str(lora), triggers="mine")])
    settle(page)

    assert page.fields.lora_list.row_widgets()[0].triggers_edit.text() == "mine"


def test_a_new_file_in_a_row_replaces_the_proposed_words_but_not_typed_ones(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    other = make_trigger_lora(tmp_path / "models", "ngl.safetensors", "ngl")
    window = make_window(generate_child(tmp_path))
    page = preview_page_of(window)
    fill(page, checkpoint, "x", [lora])
    (row,) = page.fields.lora_list.row_widgets()
    assert row.triggers_edit.text() == "acl"

    row.picker.set_path(str(other))
    settle(page)
    assert row.triggers_edit.text() == "ngl"

    row.triggers_edit.setText("mine")
    row.picker.set_path(str(lora))
    settle(page)
    assert row.triggers_edit.text() == "mine"


def test_cleared_trigger_words_are_not_proposed_again_after_a_restart(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    first = make_window(generate_child(tmp_path))
    page = preview_page_of(first)
    fill(page, checkpoint, "x", [lora])
    page.fields.lora_list.row_widgets()[0].triggers_edit.setText("")
    settle(page)

    second = make_window(generate_child(tmp_path))
    again = preview_page_of(second)
    settle(again)

    assert again.fields.lora_list.rows()[0].path == str(lora)
    assert again.fields.lora_list.row_widgets()[0].triggers_edit.text() == ""


def test_trigger_words_that_cannot_be_read_are_said(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from anima_merger.viewmodel import preview_triggers

    def broken(_path: str) -> tuple[str, ...]:
        raise ValueError("odd metadata")

    monkeypatch.setattr(preview_triggers, "suggested_triggers", broken)
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)

    fill(page, checkpoint, "x", [lora])

    row = page.fields.lora_list.row_widgets()[0]
    assert row.triggers_edit.text() == ""
    assert row.note_label.isVisible() and "could not be read" in row.note_label.text()


def test_a_damaged_remembered_form_opens_an_empty_page(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    store.setValue(MEMORY_KEY, '{"version": 1, "prompt": [')

    window = make_window(generate_child(tmp_path))
    page = preview_page_of(window)
    settle(page)

    assert page.fields.prompt_edit.toPlainText() == ""
    assert not page.start_button.isEnabled()


def test_a_lora_with_a_text_encoder_part_says_it_is_not_applied(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    with_te = make_lora(tmp_path / "models", "te.safetensors", text_encoder=True)
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)

    fill(page, checkpoint, "x", [with_te])

    note = page.fields.lora_list.row_widgets()[0].note_label
    assert note.isVisible() and "text encoder" in note.text()


def test_the_template_goes_around_the_prompt(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    page = preview_page_of(window)
    page.fields.prompt_template_edit.setText("masterpiece, {PROMPT}, best quality")
    page.fields.negative_template_edit.setText("lowres")
    page.fields.negative_edit.setPlainText("blurry")

    fill(page, checkpoint, "1girl")

    sent = page.fields.sent_view.toPlainText()
    assert sent == "masterpiece, 1girl, best quality\nNegative: lowres, blurry"


def test_check_runs_generate_check_and_says_an_image_could_be_made(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])

    page.check_button.click()
    wait_job(page)

    args = args_of(window)
    assert args[0] == "generate" and args[-1] == "--check"
    assert "--prompt=acl, 1girl" in args and f"--lora={lora}" in args
    assert "could be made" in page.result_label.text()
    assert "28 blocks" in page.details_view.toPlainText()
    assert not page.image_view.isVisible()


def test_start_shows_the_progress_then_the_image_and_opens_it(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    opened: list[QUrl] = []
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path, steps=10, delay=0.1))
    window.show()
    page = preview_page_of(window)
    page._open_url = opened.append
    fill(page, checkpoint, "1girl")
    page.fields.seed_edit.setText("7")
    settle(page)

    page.start_button.click()
    wait_until(
        lambda: page.job_box.progress_bar.isVisible() and page.job_box.progress_bar.value() > 0
    )
    assert "Generating" in page.job_box.job_label.text()
    wait_job(page)

    image = out_of(args_of(window))  # named by the page as generate would name it
    assert image.name.startswith("base_s7_") and image.parent.name == "generated"
    assert page.image_path == image
    assert str(image) in page.result_label.text()
    assert page.image_view.has_image() and page.image_buttons.isVisible()
    assert not page.job_box.progress_bar.isVisible()
    page.open_image_button.click()
    page.open_folder_button.click()
    assert [url.toLocalFile() for url in opened] == [str(image), str(image.parent)]


def test_again_with_another_seed_makes_a_new_image(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    page.fields.seed_edit.setText("7")
    settle(page)
    page.start_button.click()
    wait_job(page)

    page.again_button.click()
    wait_job(page)

    seed = page.fields.seed_edit.text()
    assert seed != "7" and f"--seed={seed}" in args_of(window)
    assert page.image_path == out_of(args_of(window))
    assert page.image_path.name.startswith(f"base_s{seed}_")


def test_again_is_off_while_an_image_file_is_chosen(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    page.fields.output.set_path(str(tmp_path / "mine.png"))
    settle(page)
    page.start_button.click()
    wait_job(page)

    assert page.image_path == tmp_path / "mine.png"
    assert not page.again_button.isEnabled()
    assert "Image file" in page.again_button.toolTip()
    page.again_with_new_seed()
    assert len(window.worker.queue.snapshots()) == 1  # nothing queued


def test_again_is_off_while_the_form_has_a_problem(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    page.start_button.click()
    wait_job(page)
    assert page.again_button.isEnabled()

    page.fields.prompt_edit.setPlainText("")
    settle(page)

    assert not page.again_button.isEnabled() and not page.start_button.isEnabled()


def test_the_old_image_is_hidden_while_the_next_one_is_made(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path, steps=20, delay=0.05))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")
    page.start_button.click()
    wait_job(page)
    assert page.image_view.isVisible()

    page.again_button.click()

    assert not page.image_view.isVisible() and not page.image_buttons.isVisible()
    assert page.image_path is None
    wait_job(page)
    assert page.image_view.isVisible()


def test_cancel_stops_the_image(make_window: MakeWindow, qtbot: QtBot, tmp_path: Path) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path, steps=600, delay=0.1))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")

    page.start_button.click()
    wait_until(lambda: page.job_box.progress_bar.value() > 0)
    page.job_box.cancel_button.click()
    wait_job(page)

    assert "cancelled" in page.result_label.text()
    assert page.image_path is None and not page.image_buttons.isVisible()


def test_a_wrong_value_or_a_taken_file_blocks_start(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    checkpoint, _ = make_files(tmp_path / "models")
    taken = tmp_path / "taken.png"
    taken.write_bytes(b"x")
    window = make_window(generate_child(tmp_path))
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl")

    page.fields.format_combo.setCurrentIndex(page.fields.format_combo.findData("custom"))
    page.fields.width_edit.setText("1000")
    page.fields.output.set_path(str(taken))
    settle(page)

    assert not page.start_button.isEnabled()
    text = page.todo_label.text()
    assert "multiples of 32" in text and "cannot be used" in text


def test_simple_mode_hides_the_advanced_values_and_says_they_are_set(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.show()
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    page.fields.steps_edit.setText("20")

    window.modes.set_mode(UiMode.SIMPLE)

    assert not page.fields.steps_edit.isVisible()
    assert "steps 20" in page.fields.hidden_note.text()
    assert page.fields.prompt_edit.isVisible() and page.fields.seed_edit.isVisible()


def test_the_list_takes_at_most_eight_loras(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    page = preview_page_of(window)
    lora_list = page.fields.lora_list

    while lora_list.add_row():
        pass

    assert len(lora_list.row_widgets()) == MAX_PAGE_LORAS
    assert not lora_list.add_button.isEnabled()
    assert not lora_list.row_widgets()[0].weights_button.isVisible()


def test_the_form_is_remembered_for_the_next_run_except_the_image_file(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    checkpoint, lora = make_files(tmp_path / "models")
    first = make_window(generate_child(tmp_path))
    page = preview_page_of(first)
    page.fields.output.set_path(str(tmp_path / "x.png"))
    fill(page, checkpoint, "1girl", [lora])
    page.fields.seed_edit.setText("123")
    assert store.value(MEMORY_KEY)

    second = make_window(generate_child(tmp_path))
    again = preview_page_of(second)
    settle(again)

    assert again.fields.prompt_edit.toPlainText() == "1girl"
    assert again.fields.seed_edit.text() == "123"
    assert again.fields.checkpoint.path() == str(checkpoint)
    assert again.fields.lora_list.rows()[0].triggers == "acl"
    assert again.fields.output.path() == ""


def test_every_help_button_of_the_page_has_its_card(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(generate_child(tmp_path))
    window.modes.set_mode(UiMode.ADVANCED)
    page = preview_page_of(window)
    page.fields.lora_list.add_row()

    buttons = page.findChildren(HelpButton)

    assert len({button._key for button in buttons}) >= 15
    assert all(button.view().found for button in buttons)


def test_the_page_speaks_italian(make_window: MakeWindow, qtbot: QtBot, tmp_path: Path) -> None:
    from anima_merger.i18n import set_language

    set_language("it")
    checkpoint, lora = make_files(tmp_path / "models")
    window = make_window(generate_child(tmp_path))
    window.show()
    page = preview_page_of(window)
    fill(page, checkpoint, "1girl", [lora])

    assert page.start_button.text() == "Avvia"
    assert page.fields.format_combo.currentText() == "Quadrata, 1024 x 1024"
    assert "Parole trigger" in [label.text() for label in page.findChildren(type(page.ready_label))]
    assert "Runtime e modelli" in page.ready_label.text()
    page.check_button.click()
    wait_job(page)
    assert "Con queste scelte si può fare un'immagine" in page.result_label.text()


def test_a_field_past_the_limits_does_not_erase_what_is_remembered(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, store: QSettings
) -> None:
    checkpoint, _lora = make_files(tmp_path / "models")
    page = preview_page_of(make_window(generate_child(tmp_path)))
    fill(page, checkpoint, "a girl", [])
    page.fields.prompt_edit.setPlainText("x" * 5000)
    settle(page)

    again = preview_page_of(make_window(generate_child(tmp_path)))
    settle(again)

    assert again.fields.current_form().checkpoint == str(checkpoint)
    assert again.fields.prompt_edit.toPlainText() == "a girl"


def test_a_model_with_the_semantic_connector_keeps_start_off_and_says_why(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    v11 = safety_helpers.checkpoint(tmp_path, 52, name="v11.safetensors", connector=True)
    plain = safety_helpers.checkpoint(tmp_path, 52, name="plain.safetensors")
    page = preview_page_of(make_window(generate_child(tmp_path)))

    fill(page, v11.header.path, "1girl")

    assert not page.start_button.isEnabled() and not page.check_button.isEnabled()
    assert "has the Semantic Connector (Anima-3.8B v1.1)" in page.todo_label.text()

    fill(page, plain.header.path, "1girl")

    assert page.start_button.isEnabled()
    assert "Semantic Connector" not in page.todo_label.text()
