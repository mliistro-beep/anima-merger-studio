"""Civitai in the window: the choice in Settings, the Civitai tab of the Library detail, the
search as a job of the Queue and the trigger words of Civitai. No request reaches Civitai: the
answers are written in the index, and the job that runs finds Civitai turned off."""

from pathlib import Path

from PySide6.QtCore import QUrl
from pytestqt.qtbot import QtBot

from anima_merger.core.hashing import sha256_of_file
from anima_merger.library.civitai_parse import facts_from_version, with_model
from anima_merger.library.index_file import load_index, save_index
from anima_merger.runtime.settings import load_settings, save_settings, with_civitai_sites
from tests.unit.civitai_helpers import model_answer, version_answer

from .conftest import MakeWindow
from .library_helpers import cell, index_file, scanned_window, select, settings_page, wait_idle


def _answer_for_acl(tmp_path: Path) -> str:
    """Write in the index what Civitai would say about the last epoch of `acl`."""
    path = index_file(tmp_path)
    index = load_index(path)
    acl = next(item for item in index.files if item.path.name == "acl.safetensors")
    sha = sha256_of_file(acl.path)
    answer = with_model(facts_from_version(version_answer(sha=sha), sha, "red", 1), model_answer())
    files = tuple(
        item.model_copy(update={"sha256": sha}) if item == acl else item for item in index.files
    )
    save_index(path, index.model_copy(update={"files": files, "civitai": (answer,)}))
    return sha


def test_civitai_is_off_until_chosen_in_settings(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    tab = page.detail.civitai_tab
    assert "Civitai is off" in tab.note_label.text() and not tab.look_up_button.isEnabled()

    box = settings_page(window).civitai_box
    assert not box.on_box.isChecked() and not box.site_combo.isEnabled()
    box.on_box.setChecked(True)
    assert load_settings(settings_path).civitai_sites == "both"
    wait_idle(qtbot, page)
    select(page, "acl")
    assert "Not looked up yet" in tab.note_label.text() and tab.look_up_button.isEnabled()

    box.site_combo.setCurrentIndex(2)
    box.site_combo.activated.emit(2)
    assert load_settings(settings_path).civitai_sites == "red"
    box.on_box.setChecked(False)
    assert load_settings(settings_path).civitai_sites == "off"
    assert box.message_label.text() == "Civitai is off."


def test_an_answer_is_shown_its_page_opened_and_its_words_used(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    save_settings(settings_path, with_civitai_sites(load_settings(settings_path), "both"))
    _answer_for_acl(tmp_path)
    page.refresh()
    wait_idle(qtbot, page)
    select(page, "acl")
    tab = page.detail.civitai_tab
    assert cell(tab.table, 0, 1) == "civitai.red"
    assert tab.again_button.isEnabled() and not tab.look_up_button.isEnabled()
    opened: list[QUrl] = []
    tab.open_url = lambda url: opened.append(url)
    tab.open_button.click()
    assert opened[0].toString().startswith("https://civitai.red/models/264290")

    asked: list[str] = []

    def confirm(text: str) -> bool:
        asked.append(text)
        return True

    page.confirm = confirm
    tab.words_button.click()
    wait_idle(qtbot, page)
    assert "abstractionism" in asked[0]
    run = next(item for item in load_index(index_file(tmp_path)).runs if item.name == "acl")
    assert run.data.triggers == ("abstractionism", "brush stroke", "traditional media")
    assert "trigger words of Civitai are saved" in page.message_label.text()


def test_the_search_runs_in_the_queue_and_says_why_it_failed(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    save_settings(settings_path, with_civitai_sites(load_settings(settings_path), "com"))
    page.refresh()
    wait_idle(qtbot, page)
    select(page, "acl")
    # turned off behind the page's back: the command refuses, nothing is sent
    save_settings(settings_path, with_civitai_sites(load_settings(settings_path), "off"))
    page.detail.civitai_tab.look_up_button.click()
    assert page.is_looking_up() and not page.scan_button.isEnabled()
    qtbot.waitUntil(lambda: not page.is_looking_up(), timeout=60_000)
    assert "Civitai search failed" in page.message_label.text()
    assert "turned off" in page.message_label.text()


def test_the_whole_library_can_be_looked_up_with_nothing_selected(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    settings_page(window).civitai_box.on_box.setChecked(True)  # taken at once by the page
    tab = page.detail.civitai_tab
    page.table.clearSelection()
    assert tab.all_button.isEnabled() and not tab.look_up_button.isEnabled()
    page.civitai.job_id = 999  # as if a search ran
    page.scan()
    assert "Wait for the Civitai search" in page.message_label.text() and not page.is_scanning()
    page._update_buttons()
    assert not tab.all_button.isEnabled() and not page.scan_button.isEnabled()
    page.civitai.job_id = None


def test_using_the_words_drops_unsaved_typing_only_when_the_user_says_yes(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    save_settings(settings_path, with_civitai_sites(load_settings(settings_path), "both"))
    _answer_for_acl(tmp_path)
    page.refresh()
    wait_idle(qtbot, page)
    select(page, "acl")
    page.user_box.proposed_check.setChecked(False)
    page.user_box.triggers_edit.setText("typed")
    asked: list[str] = []

    def no(text: str) -> bool:
        asked.append(text)
        return False

    page.confirm = no
    page.detail.civitai_tab.words_button.click()
    assert "did not save is dropped" in asked[0]
    assert page.user_box.triggers_edit.text() == "typed" and not page._writer.is_running()

    page.confirm = lambda text: True
    page.detail.civitai_tab.words_button.click()
    wait_idle(qtbot, page)
    assert page.user_box.triggers_edit.text() == "abstractionism, brush stroke, traditional media"
    assert not page.user_box.is_dirty()


def test_a_choice_that_cannot_be_saved_shows_the_saved_one_again(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window = make_window()
    box = settings_page(window).civitai_box
    folder = settings_path.parent
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o500)  # the settings file cannot be written
    try:
        box.on_box.setChecked(True)
    finally:
        folder.chmod(0o700)
    assert not box.on_box.isChecked() and box.choice() == "off"
    assert box.message_label.text() and load_settings(settings_path).civitai_sites == "off"
