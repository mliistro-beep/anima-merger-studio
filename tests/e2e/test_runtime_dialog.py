"""The Runtime and models window: the runtime in words, and the models linked from the disk."""

import os
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication
from pytestqt.qtbot import QtBot

from anima_merger.runtime.model_check import ModelState
from anima_merger.runtime.settings import load_settings, save_settings
from anima_merger.ui.job_worker import JobWorker
from anima_merger.viewmodel.runtime_models import DOWNLOAD, download_job

from .conftest import MakeWindow
from .runtime_helpers import (
    TE_BYTES,
    TINY_TE,
    TINY_VAE,
    VAE_BYTES,
    Answers,
    krita_folder,
    make_dialog,
    model_file,
    run_models,
    wait_job,
    wait_read,
)


def state_of(dialog, key: str) -> ModelState | None:  # type: ignore[no-untyped-def]
    entry = dialog.boxes[key].entry
    return None if entry is None else entry.state


def test_the_window_shows_the_runtime_and_the_models_not_linked(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())

    text = dialog.runtime_label.text()
    assert str(tmp_path / "datadir") in text and "ANIMA_MERGER_DATA_DIR" in text
    assert "0: Card, 12.0 GB" in text
    assert "Missing steps" in text
    assert "launcher.py" in dialog.advice_label.text()
    assert dialog.copy_button.isVisible()
    for model in (TINY_TE, TINY_VAE):
        box = dialog.boxes[model.key]
        assert state_of(dialog, model.key) is ModelState.MISSING
        assert box.download_button.isVisible() and not box.unlink_button.isVisible()
    assert not dialog.verify_button.isEnabled()
    worker.shutdown()


def test_a_file_found_on_the_disk_is_checked_and_linked_where_it_is(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    found = model_file(krita_folder(tmp_path) / "vae", TINY_VAE, VAE_BYTES)
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())
    box = dialog.boxes[TINY_VAE.key]
    assert [button.isEnabled() for button in box.use_buttons] == [True]

    box.use_buttons[0].click()
    assert dialog.is_busy()
    assert not box.choose_button.isEnabled()
    wait_job(qtbot, dialog)

    assert "is linked" in dialog.message_label.text()
    assert state_of(dialog, TINY_VAE.key) is ModelState.READY
    link = load_settings(settings_path).linked_model(TINY_VAE.key)
    assert link is not None and link.path == found
    assert found.read_bytes() == VAE_BYTES
    assert box.unlink_button.isVisible() and not box.download_button.isVisible()
    assert dialog.verify_button.isEnabled()
    worker.shutdown()


def test_a_file_of_the_wrong_size_is_refused_before_any_job(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    answers = Answers()
    wrong = tmp_path / "mine" / TINY_TE.filename
    wrong.parent.mkdir()
    wrong.write_bytes(b"x")
    answers.file = str(wrong)
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, answers)

    dialog.boxes[TINY_TE.key].choose_button.click()

    assert answers.asked == ["Choose your Text encoder file"]
    assert not dialog.is_busy() and worker.queue.snapshots() == ()
    assert "this is not the Text encoder" in dialog.message_label.text()
    worker.shutdown()


def test_a_file_with_the_wrong_content_is_checked_and_not_linked(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    answers = Answers()
    answers.file = str(model_file(tmp_path / "mine", TINY_TE, b"x" * len(TE_BYTES)))
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, answers)

    dialog.boxes[TINY_TE.key].choose_button.click()
    wait_job(qtbot, dialog)

    text = dialog.message_label.text()
    assert "was not linked" in text and "SHA-256" in text
    assert state_of(dialog, TINY_TE.key) is ModelState.MISSING
    worker.shutdown()


def test_no_file_chosen_does_nothing(qtbot: QtBot, settings_path: Path) -> None:
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())

    dialog.boxes[TINY_TE.key].choose_button.click()

    assert worker.queue.snapshots() == () and dialog.message_label.text() == ""
    worker.shutdown()


def test_unlink_forgets_the_link_and_keeps_the_file(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    answers = Answers()
    answers.file = str(model_file(tmp_path / "mine", TINY_TE, TE_BYTES))
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, answers)
    dialog.boxes[TINY_TE.key].choose_button.click()
    wait_job(qtbot, dialog)

    dialog.boxes[TINY_TE.key].unlink_button.click()
    wait_read(qtbot, dialog)

    assert load_settings(settings_path).linked_models == ()
    assert Path(answers.file).is_file()
    assert "no longer linked" in dialog.message_label.text()
    assert state_of(dialog, TINY_TE.key) is ModelState.MISSING
    worker.shutdown()


def test_a_file_touched_since_the_check_is_verified_again(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    answers = Answers()
    path = model_file(tmp_path / "mine", TINY_TE, TE_BYTES)
    answers.file = str(path)
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, answers)
    dialog.boxes[TINY_TE.key].choose_button.click()
    wait_job(qtbot, dialog)
    os.utime(path, ns=(1, 1))
    dialog.refresh()
    wait_read(qtbot, dialog)
    assert state_of(dialog, TINY_TE.key) is ModelState.RECHECK
    assert "Verify" in dialog.boxes[TINY_TE.key].advice_label.text()

    dialog.verify_button.click()
    wait_job(qtbot, dialog)

    assert "as they were checked" in dialog.message_label.text()
    assert state_of(dialog, TINY_TE.key) is ModelState.READY
    worker.shutdown()


def test_a_download_asks_first_and_can_be_cancelled(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    answers = Answers()
    answers.confirm = False
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, answers)
    box = dialog.boxes[TINY_VAE.key]

    box.download_button.click()
    assert worker.queue.snapshots() == ()
    assert "huggingface.co" in answers.asked[-1]
    assert str(tmp_path / "datadir" / "models") in answers.asked[-1]

    answers.confirm = True
    box.download_button.click()
    qtbot.waitUntil(lambda: dialog.progress_bar.value() > 0, timeout=10_000)
    assert dialog.cancel_button.isVisible()
    assert "Downloading vae" in dialog.job_label.text()
    dialog.cancel_button.click()
    wait_job(qtbot, dialog)

    assert "goes on from where it stopped" in dialog.message_label.text()
    assert not dialog.progress_bar.isVisible()
    worker.shutdown()


def test_settings_that_cannot_be_read_turn_the_buttons_off(
    qtbot: QtBot, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text("{not json", encoding="utf-8")
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())

    assert "could not be read" in dialog.runtime_label.text()
    assert not dialog.boxes[TINY_TE.key].choose_button.isEnabled()
    assert not dialog.copy_button.isVisible()
    worker.shutdown()


def test_copy_the_command(qtbot: QtBot, settings_path: Path) -> None:
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())

    dialog.copy_button.click()

    assert QGuiApplication.clipboard().text() == "anima-merger setup"
    worker.shutdown()


def test_the_settings_page_opens_the_window_and_follows_its_links(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    from anima_merger.runtime.model_catalog import VAE

    window = make_window(run_models)
    window.show()
    page = window.settings_page
    assert page.runtime_button.isEnabled()

    page.runtime_button.click()
    dialog = window.runtime_dialog
    assert dialog is not None and dialog.isVisible()
    wait_read(qtbot, dialog)
    dialog.close()
    page.runtime_button.click()
    assert window.runtime_dialog is dialog  # made once, kept
    wait_read(qtbot, dialog)

    # A link saved meanwhile (by the window's job) shows in the table of the page.
    path = tmp_path / "vae.safetensors"
    path.write_bytes(b"v")
    from anima_merger.runtime.settings import LinkedModel, Settings

    info = path.stat()
    link = LinkedModel(key=VAE.key, path=path, size=1, sha256="0" * 64, mtime_ns=info.st_mtime_ns)
    save_settings(settings_path, Settings(linked_models=(link,)))
    dialog.models_changed.emit()

    table = page.models_table
    items = [table.item(row, 2) for row in range(table.rowCount())]
    rows = [item.text() for item in items if item is not None]
    assert str(path) in rows


def test_a_link_waiting_behind_another_job_can_be_cancelled(
    qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    model_file(krita_folder(tmp_path) / "vae", TINY_VAE, VAE_BYTES)
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())
    other = worker.submit(download_job(TINY_TE))  # started elsewhere: the link has to wait
    box = dialog.boxes[TINY_VAE.key]

    box.use_buttons[0].click()
    assert dialog.is_busy() and dialog.cancel_button.isVisible()
    dialog.cancel_button.click()
    wait_job(qtbot, dialog)

    assert "nothing was linked" in dialog.message_label.text()
    assert state_of(dialog, TINY_VAE.key) is ModelState.MISSING
    worker.cancel(other.job_id)
    worker.shutdown()


def test_a_job_keeps_its_place_when_the_window_is_closed_and_opened_again(
    make_window: MakeWindow, qtbot: QtBot
) -> None:
    window = make_window(run_models)
    window.show()
    dialog = window.open_runtime_dialog()
    wait_read(qtbot, dialog)
    dialog._submit(DOWNLOAD, TINY_VAE, download_job(TINY_VAE))
    qtbot.waitUntil(lambda: dialog.progress_bar.value() > 0, timeout=10_000)

    dialog.close()
    assert window.worker.is_busy()
    assert window.open_runtime_dialog() is dialog
    wait_read(qtbot, dialog)

    assert dialog.is_busy() and dialog.cancel_button.isVisible()
    dialog.cancel_button.click()
    wait_job(qtbot, dialog)
    assert "goes on from where it stopped" in dialog.message_label.text()


def test_closing_the_app_stops_a_job_of_the_window(make_window: MakeWindow, qtbot: QtBot) -> None:
    window = make_window(run_models, confirm_close=lambda _running: True)
    window.show()
    dialog = window.open_runtime_dialog()
    wait_read(qtbot, dialog)
    dialog._submit(DOWNLOAD, TINY_VAE, download_job(TINY_VAE))
    qtbot.waitUntil(lambda: dialog.progress_bar.value() > 0, timeout=10_000)

    window.close()

    assert not window.worker.is_busy()
    assert not dialog.is_busy()
    assert "goes on from where it stopped" in dialog.message_label.text()


def test_no_job_starts_once_the_app_is_closing(qtbot: QtBot, settings_path: Path) -> None:
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())
    worker.shutdown()

    dialog.verify()

    assert not dialog.is_busy()
    assert "closing" in dialog.message_label.text()


def test_the_window_reads_again_when_the_settings_are_saved(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR")
    window = make_window(run_models)
    window.show()
    dialog = window.open_runtime_dialog()
    wait_read(qtbot, dialog)
    page = window.settings_page
    page.data_dir_picker.set_path(str(tmp_path / "newdata"))

    page.save_button.click()
    wait_read(qtbot, dialog)

    assert dialog.report is not None and dialog.report.data_dir == tmp_path / "newdata"


def test_the_download_question_is_plain_text(qtbot: QtBot, settings_path: Path) -> None:
    worker = JobWorker(run=run_models)
    dialog = make_dialog(qtbot, worker, settings_path, Answers())

    box = dialog._question_box("<b>/models</b>")

    assert box.textFormat() is Qt.TextFormat.PlainText
    assert box.text() == "<b>/models</b>"
    worker.shutdown()
