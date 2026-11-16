"""Closing the window with work running, and the Settings page with a temporary config folder."""

import json
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel, QTableWidget
from pytestqt.qtbot import QtBot

from anima_merger.jobs.queue import JobSnapshot, JobStatus
from anima_merger.jobs.spec import JobSpec
from anima_merger.runtime import settings_edit
from anima_merger.runtime.settings import LinkedModel, Settings, load_settings, save_settings
from anima_merger.ui.main_window import MainWindow

from . import fakes
from .conftest import MakeWindow

TIMEOUT_MS = 20_000


def text(table: QTableWidget, row: int, column: int) -> str:
    item = table.item(row, column)
    assert item is not None
    return item.text()


def start_long_job(window: MainWindow, qtbot: QtBot, pid_file: Path) -> int:
    window.worker.submit(JobSpec("long", ("convert", str(pid_file))))
    qtbot.waitUntil(lambda: fakes.read_pid(pid_file) is not None, timeout=TIMEOUT_MS)
    pid = fakes.read_pid(pid_file)
    assert pid is not None
    return pid


def test_closing_the_window_with_a_running_job_leaves_no_process(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    window = make_window(fakes.run_script(fakes.LONG))
    window.show()
    outcomes: list[JobSnapshot] = []
    window.worker.outcome.connect(outcomes.append)
    pid = start_long_job(window, qtbot, tmp_path / "pid")
    window.worker.submit(JobSpec("waiting", ("convert", str(tmp_path / "pid2"))))

    window.close()

    assert fakes.process_is_gone(pid)
    assert not window.worker.is_busy()
    assert not window.isVisible()
    assert {o.label: o.status for o in outcomes} == {
        "long": JobStatus.CANCELLED,
        "waiting": JobStatus.CANCELLED,
    }
    assert fakes.read_pid(tmp_path / "pid2") is None  # the waiting job never started


def test_the_user_is_asked_before_closing_with_work_running_and_may_stay(
    make_window: MakeWindow, qtbot: QtBot, tmp_path: Path
) -> None:
    asked: list[int] = []

    def refuse(running: int) -> bool:
        asked.append(running)
        return False

    window = make_window(fakes.run_script(fakes.LONG), confirm_close=refuse)
    window.show()
    pid = start_long_job(window, qtbot, tmp_path / "pid")

    window.close()

    assert asked == [1]
    assert window.isVisible()
    assert not fakes.process_is_gone(pid)
    window.worker.cancel(1)
    qtbot.waitUntil(lambda: fakes.process_is_gone(pid), timeout=TIMEOUT_MS)


def test_closing_an_idle_window_asks_nothing(make_window: MakeWindow) -> None:
    def never(running: int) -> bool:
        raise AssertionError("nothing is running")

    window = make_window(confirm_close=never)
    window.show()

    window.close()

    assert not window.isVisible()


def write_settings(path: Path, data: dict[str, object] | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = data if isinstance(data, str) else json.dumps({"version": 1, **data})
    path.write_text(text, encoding="utf-8")


def test_the_settings_page_shows_the_saved_choices(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    write_settings(
        settings_path,
        {
            "data_dir": str(tmp_path / "mydata"),
            "images_dir": str(tmp_path / "pics"),
            "gpu_index": 2,
            "explanation_language": "it",
        },
    )

    page = make_window().settings_page

    assert page.data_dir_picker.path() == str(tmp_path / "mydata")
    assert page.images_dir_picker.path() == str(tmp_path / "pics")
    assert page.gpu_spin.value() == 2
    assert page.language_combo.currentData() == "it"
    assert page.save_button.isEnabled()


def test_the_page_shows_defaults_without_a_settings_file(
    make_window: MakeWindow, settings_path: Path
) -> None:
    page = make_window(locale_name="it_IT").settings_page

    assert not settings_path.exists()
    assert page.data_dir_picker.path() == ""
    assert page.gpu_spin.value() == page.gpu_spin.minimum()
    assert page.gpu_spin.specialValueText() == "Automatic"
    assert page.language_combo.currentData() is None
    assert "Italiano" in page.language_combo.currentText()
    assert "ANIMA_MERGER_DATA_DIR" in page.data_dir_note.text()


def test_the_default_language_follows_the_system(make_window: MakeWindow) -> None:
    english = make_window(locale_name="de_DE").settings_page
    italian = make_window(locale_name="it_IT").settings_page

    assert "English" in english.language_combo.currentText()
    assert "Italiano" in italian.language_combo.currentText()


def test_saving_writes_the_file_and_says_so(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page = make_window().settings_page
    saved: list[object] = []
    page.settings_saved.connect(saved.append)
    page.images_dir_picker.set_path(str(tmp_path / "pics"))
    page.gpu_spin.setValue(1)
    page.language_combo.setCurrentIndex(page.language_combo.findData("en"))

    page.save_button.click()

    data = json.loads(settings_path.read_text(encoding="utf-8"))
    assert data["images_dir"] == str(tmp_path / "pics")
    assert data["gpu_index"] == 1
    assert data["explanation_language"] == "en"
    assert data["version"] == 1
    assert "Saved" in page.message_label.text()
    assert len(saved) == 1
    assert settings_path.stat().st_mode & 0o777 == 0o600


def test_a_changed_data_folder_is_saved_with_a_note_about_the_restart(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    page = make_window().settings_page
    page.data_dir_picker.set_path(str(tmp_path / "newdata"))

    page.save_button.click()

    assert json.loads(settings_path.read_text(encoding="utf-8"))["data_dir"] == str(
        tmp_path / "newdata"
    )
    assert "next time the app starts" in page.message_label.text()


def test_saving_keeps_what_the_page_does_not_edit(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    link = {
        "key": "vae",
        "path": str(tmp_path / "vae.safetensors"),
        "size": 5,
        "sha256": "a" * 64,
        "mtime_ns": 1,
    }
    write_settings(settings_path, {"linked_models": [link]})
    page = make_window().settings_page
    page.gpu_spin.setValue(0)

    page.save_button.click()

    data = json.loads(settings_path.read_text(encoding="utf-8"))
    assert data["linked_models"] == [link]
    assert data["gpu_index"] == 0


def test_an_unusable_value_is_explained_and_the_file_is_not_touched(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path
) -> None:
    write_settings(settings_path, {"gpu_index": 1})
    before = settings_path.read_text(encoding="utf-8")
    page = make_window().settings_page
    page.data_dir_picker.set_path("relative/folder")

    page.save_button.click()

    assert "Data folder" in page.message_label.text()
    assert "full path" in page.message_label.text()
    assert settings_path.read_text(encoding="utf-8") == before


def test_the_root_of_a_disk_is_refused_as_the_data_folder(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path
) -> None:
    page = make_window().settings_page
    page.data_dir_picker.set_path("/")

    page.save_button.click()

    assert "root of a disk" in page.message_label.text()
    assert not settings_path.exists()


def test_a_damaged_settings_file_is_explained_and_never_overwritten(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path
) -> None:
    write_settings(settings_path, '{"version": 1, "gpu_index": ')
    before = settings_path.read_text(encoding="utf-8")

    page = make_window().settings_page

    assert "not valid JSON" in page.message_label.text()
    assert not page.save_button.isEnabled()
    assert not page.gpu_spin.isEnabled()
    assert page.reload_button.isEnabled()
    assert settings_path.read_text(encoding="utf-8") == before


def test_reload_picks_up_a_file_fixed_by_hand(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path
) -> None:
    write_settings(settings_path, "not json")
    page = make_window().settings_page
    assert not page.save_button.isEnabled()

    write_settings(settings_path, {"gpu_index": 3})
    page.reload_button.click()

    assert page.save_button.isEnabled()
    assert page.gpu_spin.value() == 3
    assert page.message_label.text() == ""


def test_a_settings_file_from_a_newer_app_is_explained(
    make_window: MakeWindow, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True)
    settings_path.write_text('{"version": 9}', encoding="utf-8")

    page = make_window().settings_page

    assert "newer version" in page.message_label.text()
    assert not page.save_button.isEnabled()


def test_a_file_from_before_the_language_setting_still_loads(
    make_window: MakeWindow, settings_path: Path
) -> None:
    write_settings(settings_path, {"gpu_index": 1})

    page = make_window().settings_page

    assert page.save_button.isEnabled()
    assert page.language_combo.currentData() is None


def test_the_linked_models_are_listed_read_only_with_their_state(
    make_window: MakeWindow,
) -> None:
    page = make_window().settings_page

    table = page.models_table
    assert table.rowCount() == 2
    assert table.editTriggers() == table.EditTrigger.NoEditTriggers
    assert [text(table, row, 0) for row in range(2)] == ["Text encoder Qwen3 0.6B", "VAE"]
    assert all(text(table, row, 1) == "Not linked" for row in range(2))
    assert "anima-merger models link" in text(table, 0, 3)


def test_revert_puts_back_the_saved_values(make_window: MakeWindow, qtbot: QtBot) -> None:
    page = make_window().settings_page
    page.gpu_spin.setValue(5)
    page.data_dir_picker.set_path("/somewhere")

    page.reload_button.click()

    assert page.gpu_spin.value() == page.gpu_spin.minimum()
    assert page.data_dir_picker.path() == ""


def test_the_environment_of_the_tests_is_not_the_one_of_the_user(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    window = make_window()

    assert window.settings_path.is_relative_to(tmp_path)
    assert QApplication.instance() is not None


def test_saving_keeps_a_link_made_while_the_page_was_open(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    page = make_window().settings_page
    link = LinkedModel(
        key="vae", path=tmp_path / "vae.safetensors", size=5, sha256="a" * 64, mtime_ns=1
    )
    save_settings(settings_path, Settings(linked_models=(link,)))  # `models link` meanwhile
    page.gpu_spin.setValue(2)

    page.save_button.click()

    saved = load_settings(settings_path)
    assert saved.linked_models == (link,)
    assert saved.gpu_index == 2
    assert text(page.models_table, 1, 1) != "Not linked"  # the table shows the fresh file


def test_a_settings_file_damaged_meanwhile_is_explained_and_not_saved_over(
    make_window: MakeWindow, settings_path: Path
) -> None:
    page = make_window().settings_page
    write_settings(settings_path, "broken {")
    page.gpu_spin.setValue(2)

    page.save_button.click()

    assert "not valid JSON" in page.message_label.text()
    assert settings_path.read_text(encoding="utf-8") == "broken {"


def test_a_new_data_folder_goes_through_the_checks_of_setup_and_shows_the_warnings(
    make_window: MakeWindow,
    settings_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings_edit, "check_data_dir_access", lambda paths: ("be careful here",))
    page = make_window().settings_page
    page.data_dir_picker.set_path(str(tmp_path / "newdata"))

    page.save_button.click()

    assert load_settings(settings_path).data_dir == tmp_path / "newdata"
    assert "be careful here" in page.warning_label.text()
    assert "Saved" in page.message_label.text()


def test_a_data_folder_others_can_write_is_refused_and_not_saved(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "shared"
    folder.mkdir()
    folder.chmod(0o777)
    page = make_window().settings_page
    page.data_dir_picker.set_path(str(folder))
    try:
        page.save_button.click()
    finally:
        folder.chmod(0o700)

    assert "chmod" in page.message_label.text()
    assert not settings_path.exists()


def test_a_data_folder_that_is_a_link_is_saved_like_setup_does(
    make_window: MakeWindow, settings_path: Path, tmp_path: Path
) -> None:
    (tmp_path / "real").mkdir(mode=0o700)
    (tmp_path / "link").symlink_to(tmp_path / "real")
    page = make_window().settings_page
    page.data_dir_picker.set_path(str(tmp_path / "link"))

    page.save_button.click()

    assert settings_path.exists()
    assert str(tmp_path / "link") in settings_path.read_text()


def test_the_settings_folder_itself_is_refused_as_the_data_folder(
    make_window: MakeWindow, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True)
    page = make_window().settings_page
    page.data_dir_picker.set_path(str(settings_path.parent))

    page.save_button.click()

    assert "settings" in page.message_label.text()
    assert not settings_path.exists()


def test_an_unchanged_data_folder_does_not_block_other_changes(
    make_window: MakeWindow,
    settings_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_settings(settings_path, Settings(data_dir=tmp_path / "data"))
    page = make_window().settings_page

    def never(*_args: object) -> object:
        raise AssertionError("the folder did not change")

    monkeypatch.setattr(settings_edit, "check_data_dir_access", never)
    page.gpu_spin.setValue(1)
    page.save_button.click()

    assert load_settings(settings_path).gpu_index == 1
    assert "next time the app starts" not in page.message_label.text()


def test_a_config_folder_others_can_write_gets_a_warning_in_the_page(
    make_window: MakeWindow, settings_path: Path
) -> None:
    settings_path.parent.mkdir(parents=True)
    settings_path.parent.chmod(0o777)
    try:
        page = make_window().settings_page
        warning = page.warning_label.text()
    finally:
        settings_path.parent.chmod(0o700)

    assert "other users" in warning


def test_a_private_config_folder_has_no_warning(make_window: MakeWindow) -> None:
    assert make_window().settings_page.warning_label.text() == ""


def test_every_label_of_the_settings_page_is_plain_text(
    make_window: MakeWindow, tmp_path: Path
) -> None:
    page = make_window().settings_page
    a_file = tmp_path / "<b>file"
    a_file.write_text("x", encoding="utf-8")
    page.data_dir_picker.set_path(str(a_file))
    page.save_button.click()

    labels = page.findChildren(QLabel)

    assert labels
    assert all(label.textFormat() == Qt.TextFormat.PlainText for label in labels)
    assert "<b>file" in page.message_label.text()
