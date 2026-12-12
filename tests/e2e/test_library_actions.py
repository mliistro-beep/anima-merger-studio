"""What the Library page does with an epoch: hand it to another page, or move epochs to the
trash. The trash is the real one of the system, inside the test's own home: only copies made
by the test are moved."""

from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from anima_merger.history.journal import append_entry, journal_file
from anima_merger.library.index_file import load_index
from anima_merger.ui.analysis_page import AnalysisPage
from anima_merger.ui.compat_page import CompatPage
from anima_merger.ui.preview_page import PreviewPage
from anima_merger.viewmodel.analysis_form import AnalysisMode
from tests.unit.history_helpers import entry

from .conftest import MakeWindow
from .library_helpers import index_file, scanned_window, select, wait_idle
from .preview_helpers import settle


def test_an_epoch_goes_to_the_analysis_page(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")

    page.action_bar.analyze_button.click()

    analysis = window.stack.currentWidget()
    assert isinstance(analysis, AnalysisPage)
    assert analysis.fields.mode() is AnalysisMode.FILE
    assert analysis.fields.file.path() == str(lib / "acl" / "acl.safetensors")
    assert not analysis.is_running()


def test_loras_are_added_to_the_compatibility_list_once(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    for name in ("acl", "ink", "acl"):
        window.show_page("library")
        select(page, name)
        page.action_bar.compat_button.click()

    compat = window.stack.currentWidget()
    assert isinstance(compat, CompatPage)
    paths = [row.path for row in compat.fields.current_form().loras if row.path]
    assert paths == [str(lib / "acl" / "acl.safetensors"), str(lib / "ink" / "ink.safetensors")]


def test_the_preview_takes_the_words_of_the_library(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.user_box.proposed_check.setChecked(False)
    page.user_box.triggers_edit.setText("alice, red hair")
    page.user_box.save_button.click()
    wait_idle(qtbot, page)

    page.action_bar.preview_button.click()

    preview = window.stack.currentWidget()
    assert isinstance(preview, PreviewPage)
    settle(preview)
    (row,) = preview.fields.lora_list.row_widgets()
    assert row.triggers_edit.text() == "alice, red hair"
    assert "LoRA Library" in row.note_label.text()


def test_the_preview_proposes_the_words_of_the_file_without_library_words(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "ink")

    page.action_bar.preview_button.click()

    preview = window.stack.currentWidget()
    assert isinstance(preview, PreviewPage)
    settle(preview)
    (row,) = preview.fields.lora_list.row_widgets()
    assert row.triggers_edit.text() == "ink"
    assert "LoRA Library" not in row.note_label.text()


def test_keep_only_this_epoch_moves_the_others_to_the_trash(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    (tmp_path / "data").mkdir(exist_ok=True)  # the trash of the test's home goes in it
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    asked: list[str] = []

    def accept(text: str) -> bool:
        asked.append(text)
        return True

    page.confirm = accept

    page.action_bar.keep_only_button.click()
    wait_idle(qtbot, page)

    first = lib / "acl" / "acl-000001.safetensors"
    assert "acl-000001.safetensors" in asked[0] and "Nothing is deleted" in asked[0]
    assert not first.exists()
    assert (tmp_path / "data" / "Trash" / "files" / first.name).is_file()
    assert (lib / "acl" / "acl.safetensors").is_file()
    assert page.message_label.text() == "1 file moved to the trash."
    assert [p.name for p in (f.path for f in load_index(index_file(tmp_path)).files)] == [
        "acl.safetensors",
        "ink.safetensors",
    ]
    assert page.detail.epochs_table.rowCount() == 1


def test_the_chosen_epoch_is_never_moved(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.detail.choose_button.click()  # the last epoch, selected, becomes the chosen one
    wait_idle(qtbot, page)
    assert not page.action_bar.trash_button.isEnabled()

    page.trash(lib / "acl" / "acl.safetensors", keep_only=False)

    assert "is the chosen epoch" in page.message_label.text()
    assert (lib / "acl" / "acl.safetensors").is_file()


def test_without_a_trash_nothing_is_moved_and_it_is_said(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "ink")
    page.confirm = lambda text: True
    page.move_to_trash = lambda path: False
    before = index_file(tmp_path).read_bytes()

    page.action_bar.trash_button.click()
    wait_idle(qtbot, page)

    assert "no trash" in page.message_label.text()
    assert (lib / "ink" / "ink.safetensors").is_file()
    assert index_file(tmp_path).read_bytes() == before


def test_a_refused_question_moves_nothing(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.confirm = lambda text: False
    moved: list[Path] = []

    def trash(path: Path) -> bool:
        moved.append(path)
        return True

    page.move_to_trash = trash

    page.action_bar.keep_only_button.click()
    wait_idle(qtbot, page)

    assert moved == [] and (lib / "acl" / "acl-000001.safetensors").is_file()


def test_no_scan_starts_while_a_change_is_written(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    page._writer.is_running = lambda: True  # type: ignore[method-assign]

    page.scan()

    assert not page.is_scanning()
    assert "Wait until your change is saved" in page.message_label.text()


# -- files that served to make files of this app ---------------------------------------------


def made_from(tmp_path: Path, source: Path) -> Path:
    """An entry of the History: a merge of `source` that wrote a file still there."""
    out = tmp_path / "made" / "merged.safetensors"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"x")
    path = journal_file(tmp_path / "datadir")  # ANIMA_MERGER_DATA_DIR of the e2e conftest
    path.parent.mkdir(parents=True, exist_ok=True)
    append_entry(
        path,
        entry(
            1,
            outputs=({"path": out, "size": 1},),
            sources=({"path": source, "sha256": None},),
        ),
    )
    return out


def test_a_file_used_to_make_another_is_said_in_the_question(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    made_from(tmp_path, lib / "acl" / "acl-000001.safetensors")
    select(page, "acl")
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    page.confirm = refuse

    page.action_bar.keep_only_button.click()
    assert not page.action_bar.keep_only_button.isEnabled()  # the History is read first
    wait_idle(qtbot, page)

    (question,) = asked
    assert "- acl-000001.safetensors: used to make merged.safetensors (probabile" in question
    assert "put them back from the trash" in question
    assert (lib / "acl" / "acl-000001.safetensors").is_file()
    assert page.action_bar.keep_only_button.isEnabled()


def test_a_history_that_cannot_be_read_is_said_and_the_files_still_move(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    (tmp_path / "data").mkdir(exist_ok=True)  # the trash of the test's home goes in it
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    journal_file(tmp_path / "datadir").mkdir(parents=True)  # a folder where the file goes
    select(page, "acl")
    asked: list[str] = []

    def accept(text: str) -> bool:
        asked.append(text)
        return True

    page.confirm = accept

    page.action_bar.keep_only_button.click()
    wait_idle(qtbot, page)

    assert "it is not known whether" in asked[0]
    assert not (lib / "acl" / "acl-000001.safetensors").exists()


def test_a_file_never_used_gets_the_usual_question(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    made_from(tmp_path, lib / "ink" / "ink.safetensors")
    select(page, "acl")
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    page.confirm = refuse

    page.action_bar.keep_only_button.click()
    wait_idle(qtbot, page)

    assert "files of this app" not in asked[0]


def test_a_change_waits_while_the_history_is_read(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page._sources.is_running = lambda: True  # type: ignore[method-assign]
    before = index_file(tmp_path).read_bytes()

    page.user_box.proposed_check.setChecked(False)
    page.user_box.triggers_edit.setText("alice")
    page.user_box.save_button.click()

    assert "Wait until the History is read" in page.message_label.text()
    assert index_file(tmp_path).read_bytes() == before


def test_the_history_read_is_said_while_it_runs(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    page.confirm = lambda text: False

    page.action_bar.keep_only_button.click()
    assert "Reading the History" in page.message_label.text()
    wait_idle(qtbot, page)

    assert "Reading the History" not in page.message_label.text()


def test_a_library_changed_during_the_read_asks_nothing(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    _, page, lib = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    asked: list[str] = []

    def accept(text: str) -> bool:
        asked.append(text)
        return True

    page.confirm = accept

    page.action_bar.keep_only_button.click()
    assert page.state is not None
    page.state = page.state.with_index(page.state.index.model_copy(update={"files": ()}))
    wait_idle(qtbot, page)

    assert asked == []
    assert "changed while the History was read" in page.message_label.text()
    assert (lib / "acl" / "acl-000001.safetensors").is_file()


def test_an_unexpected_failure_of_the_read_is_said_in_the_question(
    make_window: MakeWindow,
    qtbot: QtBot,
    settings_path: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_args: object) -> object:
        raise ValueError("odd")

    monkeypatch.setattr("anima_merger.ui.library_page.read_uses", broken)
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    select(page, "acl")
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    page.confirm = refuse

    page.action_bar.keep_only_button.click()
    wait_idle(qtbot, page)

    assert "it is not known whether" in asked[0]
