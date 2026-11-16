"""The model picker with tiny synthetic files and a wrong one."""

import gc
import threading
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import QEvent, QThreadPool
from PySide6.QtWidgets import QApplication
from pytestqt.qtbot import QtBot

from anima_merger.core.inspect import FileReport, inspect_file
from anima_merger.ui.widgets import model_picker as picker_module
from anima_merger.ui.widgets.model_picker import ModelPicker
from tests.st_files import write_raw
from tests.synthetic import write_checkpoint, write_lora

from .helpers import wait_until


@pytest.fixture
def picker(qtbot: QtBot) -> ModelPicker:
    widget = ModelPicker("Model A")
    qtbot.addWidget(widget)
    widget.show()
    return widget


def settle(widget: ModelPicker) -> None:
    wait_until(lambda: not widget.is_reading())


def test_a_checkpoint_shows_kind_generation_blocks_and_format(
    picker: ModelPicker, tmp_path: Path
) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=40)
    counts: list[int] = []
    picker.block_count_changed.connect(counts.append)

    picker.set_path(str(path))
    settle(picker)

    text = picker.summary_label.text()
    assert "Checkpoint" in text and "Anima-2.9B" in text and "40 blocks" in text and "BF16" in text
    assert counts == [40]
    assert picker.block_count() == 40


def test_a_lora_shows_its_format_and_a_lower_bound(picker: ModelPicker, tmp_path: Path) -> None:
    path = write_lora(tmp_path / "l.safetensors", blocks=28)
    counts: list[int] = []
    picker.block_count_changed.connect(counts.append)

    picker.set_path(str(path))
    settle(picker)

    text = picker.summary_label.text()
    assert "LoRA" in text and "kohya" in text and "at least 28 blocks" in text
    assert counts == [28]


def test_typing_a_path_and_finishing_reads_the_file(picker: ModelPicker, tmp_path: Path) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    picker.picker.edit.setText(str(path))
    picker.picker.edit.editingFinished.emit()
    settle(picker)

    assert "Checkpoint" in picker.summary_label.text()


def test_a_file_that_is_not_a_model_says_what_to_do(picker: ModelPicker, tmp_path: Path) -> None:
    path = write_raw(tmp_path / "x.safetensors", b"this is not a model")
    counts: list[int] = []
    picker.block_count_changed.connect(counts.append)

    picker.set_path(str(path))
    settle(picker)

    assert "cannot be read" in picker.summary_label.text()
    assert "download" in picker.summary_label.text()
    assert counts == []
    assert picker.block_count() is None


def test_another_extension_is_refused_at_once_without_reading(
    picker: ModelPicker, tmp_path: Path
) -> None:
    (tmp_path / "m.ckpt").write_bytes(b"x")

    picker.set_path(str(tmp_path / "m.ckpt"))

    assert not picker.is_reading()
    assert "can run code" in picker.summary_label.text()
    assert picker.block_count() is None


def test_the_wrong_kind_for_the_field_is_refused(qtbot: QtBot, tmp_path: Path) -> None:
    widget = ModelPicker("Base checkpoint", expect="checkpoint")
    qtbot.addWidget(widget)
    path = write_lora(tmp_path / "l.safetensors", blocks=28)

    widget.set_path(str(path))
    settle(widget)

    assert "needs a checkpoint" in widget.summary_label.text()
    assert widget.block_count() is None


def test_clearing_the_path_clears_the_summary_and_tells_the_others(
    picker: ModelPicker, tmp_path: Path
) -> None:
    picker.set_path(str(write_checkpoint(tmp_path / "m.safetensors", blocks=28)))
    settle(picker)
    cleared: list[bool] = []
    picker.cleared.connect(lambda: cleared.append(True))

    picker.set_path("")

    assert picker.summary_label.text() == ""
    assert picker.block_count() is None
    assert cleared == [True]


def test_the_last_choice_wins_when_two_reads_overlap(picker: ModelPicker, tmp_path: Path) -> None:
    first = write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    second = write_checkpoint(tmp_path / "b.safetensors", blocks=52)

    picker.set_path(str(first))
    picker.set_path(str(second))
    settle(picker)

    assert "52 blocks" in picker.summary_label.text()
    assert picker.block_count() == 52


def test_the_header_is_read_in_a_thread_and_only_through_inspect(
    picker: ModelPicker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)
    seen: list[tuple[Path, bool]] = []

    def spy(given: str | Path) -> FileReport:
        seen.append((Path(given), threading.current_thread() is threading.main_thread()))
        return inspect_file(given)

    monkeypatch.setattr(picker_module, "inspect_file", spy)

    picker.set_path(str(path))
    settle(picker)

    assert seen == [(path, False)]


def test_an_unexpected_failure_of_the_read_is_shown_not_lost(
    picker: ModelPicker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    def broken(given: str | Path) -> FileReport:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(picker_module, "inspect_file", broken)

    picker.set_path(str(path))
    settle(picker)

    assert "could not be read" in picker.summary_label.text()
    assert picker.block_count() is None


def test_the_browse_button_accepts_only_safetensors_files(picker: ModelPicker) -> None:
    assert "*.safetensors" in picker_module.FILE_FILTER
    assert picker.picker.browse_button.isEnabled()
    assert picker.summary_label.textFormat().name == "PlainText"


def test_closing_the_widget_while_reading_does_not_crash(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    seen: list[threading.Thread] = []
    real = inspect_file

    def slow(given: str | Path) -> FileReport:
        seen.append(threading.current_thread())
        release.wait(10)
        return real(given)

    monkeypatch.setattr(picker_module, "inspect_file", slow)
    widget = ModelPicker("Model")
    widget.set_path(str(write_checkpoint(tmp_path / "m.safetensors", blocks=28)))
    wait_until(lambda: bool(seen))

    shiboken6.delete(widget)  # the field is gone while its read is in flight
    release.set()

    assert picker_module.wait_for_reads(5000)
    QApplication.processEvents()
    assert not shiboken6.isValid(widget)
    assert not seen[0].is_alive()  # the reader ended and touched no Qt object


def test_a_hung_read_never_blocks_the_application_exit(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    seen: list[threading.Thread] = []

    def hung(given: str | Path) -> FileReport:
        seen.append(threading.current_thread())
        release.wait(30)
        raise OSError(5, "gone")

    monkeypatch.setattr(picker_module, "inspect_file", hung)
    widget = ModelPicker("Model")
    qtbot.addWidget(widget)

    try:
        widget.set_path(str(write_checkpoint(tmp_path / "m.safetensors", blocks=28)))
        wait_until(lambda: bool(seen))

        assert seen[0].daemon  # the interpreter does not wait for it at exit
        assert not picker_module.wait_for_reads(50)  # and the caller can give up waiting
        assert QThreadPool.globalInstance().activeThreadCount() == 0  # not a Qt pool thread
    finally:
        release.set()
        assert picker_module.wait_for_reads(5000)


def test_a_newer_path_discards_the_result_of_a_read_that_is_still_hanging(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    first = write_checkpoint(tmp_path / "a.safetensors", blocks=28)
    second = write_checkpoint(tmp_path / "b.safetensors", blocks=52)
    real = inspect_file

    def hang_on_first(given: str | Path) -> FileReport:
        if Path(given) == first:
            release.wait(10)
        return real(given)

    monkeypatch.setattr(picker_module, "inspect_file", hang_on_first)
    widget = ModelPicker("Model")
    qtbot.addWidget(widget)

    widget.set_path(str(first))
    widget.set_path(str(second))
    settle(widget)
    release.set()
    assert picker_module.wait_for_reads(5000)
    QApplication.processEvents()

    assert "52 blocks" in widget.summary_label.text()
    assert widget.block_count() == 52


def test_fifty_fields_created_and_destroyed_while_reading_do_not_crash(
    qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = threading.Event()
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)
    real = inspect_file

    def slow(given: str | Path) -> FileReport:
        release.wait(10)
        return real(given)

    monkeypatch.setattr(picker_module, "inspect_file", slow)
    for index in range(50):
        widget = ModelPicker(f"Model {index}")
        widget.show()
        widget.set_path(str(path))
        if index % 2:
            widget.deleteLater()
        else:
            shiboken6.delete(widget)
        QApplication.processEvents()
    gc.collect()  # cyclic garbage of the fields goes here, not into a reader thread that wakes up
    release.set()

    assert picker_module.wait_for_reads(10_000)
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    QApplication.processEvents()
    assert not [w for w in QApplication.topLevelWidgets() if isinstance(w, ModelPicker)]


def test_a_read_that_fails_in_an_unexpected_way_names_the_kind_of_problem(
    picker: ModelPicker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    def broken(given: str | Path) -> FileReport:
        raise ValueError("odd header")

    monkeypatch.setattr(picker_module, "inspect_file", broken)

    picker.set_path(str(path))
    settle(picker)

    text = picker.summary_label.text()
    assert "ValueError" in text and "None" not in text and "choose it again" in text
    assert picker.block_count() is None


def test_a_failure_without_any_message_is_still_readable(
    picker: ModelPicker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)

    def broken(given: str | Path) -> FileReport:
        raise OSError()

    monkeypatch.setattr(picker_module, "inspect_file", broken)

    picker.set_path(str(path))
    settle(picker)

    text = picker.summary_label.text()
    assert "OSError" in text and "None" not in text and "()" not in text


def test_leaving_the_field_again_without_a_change_does_not_read_twice(
    picker: ModelPicker, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = write_checkpoint(tmp_path / "m.safetensors", blocks=28)
    calls: list[str] = []

    def spy(given: str | Path) -> FileReport:
        calls.append(str(given))
        return inspect_file(given)

    monkeypatch.setattr(picker_module, "inspect_file", spy)
    picker.set_path(str(path))
    settle(picker)

    picker.picker.edit.editingFinished.emit()
    settle(picker)

    assert len(calls) == 1


def test_the_same_path_is_read_again_after_an_error(picker: ModelPicker, tmp_path: Path) -> None:
    path = tmp_path / "x.safetensors"
    write_raw(path, b"not a model")
    picker.set_path(str(path))
    settle(picker)
    assert "cannot be read" in picker.summary_label.text()

    write_checkpoint(path, blocks=28)
    picker.set_path(str(path))
    settle(picker)

    assert "Checkpoint" in picker.summary_label.text()
