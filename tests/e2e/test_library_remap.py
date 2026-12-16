"""A LoRA of the Library sent to Convert and remap (M5b2): the page is filled, nothing starts."""

from pathlib import Path

import pytest
from pytestqt.qtbot import QtBot

from anima_merger.runtime.settings import Settings, save_settings
from anima_merger.ui.convert_page import ConvertPage
from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.help_card import HelpButton
from anima_merger.viewmodel.convert_form import AUTOMATIC, ConvertOperation
from tests.synthetic import write_lora

from .conftest import MakeWindow
from .convert_helpers import convert_page_of, settle
from .library_helpers import library_page, run_library, select, wait_idle


@pytest.fixture
def lib(tmp_path: Path, settings_path: Path) -> Path:
    folder = tmp_path / "lib"
    folder.mkdir()
    for blocks in (28, 40, 52):
        write_lora(folder / f"lora{blocks}.safetensors", blocks=blocks, fmt="kohya")
    save_settings(settings_path, Settings(library_dirs=(folder,)))
    return folder


class Answers:
    """The questions asked by the window; each gets `answer`."""

    def __init__(self) -> None:
        self.answer = True
        self.asked: list[str] = []

    def __call__(self, text: str) -> bool:
        self.asked.append(text)
        return self.answer


@pytest.fixture
def answers() -> Answers:
    return Answers()


@pytest.fixture
def scanned(make_window: MakeWindow, qtbot: QtBot, lib: Path, answers: Answers) -> MainWindow:
    window = make_window(run_library, confirm_replace=answers)
    window.show()
    page = library_page(window)
    wait_idle(qtbot, page)
    page.scan()
    wait_idle(qtbot, page)
    return window


def send(window: MainWindow, name: str) -> None:
    window.show_page("library")
    page = library_page(window)
    select(page, name)
    page.action_bar.remap_button.click()


@pytest.mark.parametrize("blocks", [28, 40])
def test_a_lora_is_sent_to_convert_ready_to_be_remapped(
    scanned: MainWindow, lib: Path, answers: Answers, blocks: int
) -> None:
    send(scanned, f"lora{blocks}")

    page = scanned.stack.currentWidget()
    assert isinstance(page, ConvertPage)
    settle(page)
    form = page.fields.current_form()
    assert form.file == str(lib / f"lora{blocks}.safetensors")
    assert form.operation is ConvertOperation.REMAP and form.out == ""
    assert page.fields.blocks_combo.isVisible()
    assert not page.tracker.is_busy() and answers.asked == []


def test_a_lora_of_the_largest_generation_cannot_be_sent_and_says_why(scanned: MainWindow) -> None:
    page = library_page(scanned)
    select(page, "lora52")

    button = page.action_bar.remap_button

    assert not button.isEnabled() and "largest generation" in button.toolTip()
    select(page, "lora28")
    assert button.isEnabled() and "largest generation" not in button.toolTip()


def test_a_file_already_chosen_is_replaced_only_after_a_yes(
    scanned: MainWindow, lib: Path, tmp_path: Path, answers: Answers
) -> None:
    page = convert_page_of(scanned)
    page.fields.file.set_path(str(lib / "lora40.safetensors"))
    page.fields.output.set_path(str(tmp_path / "old.safetensors"))
    page.fields.source_combo.select("40")
    settle(page)
    before = page.fields.current_form()

    answers.answer = False
    send(scanned, "lora28")
    shown = scanned.stack.currentWidget()
    assert page.fields.current_form() == before and shown is not page
    assert "Nothing was changed" in library_page(scanned).message_label.text()

    answers.answer = True
    send(scanned, "lora28")
    settle(page)
    form = page.fields.current_form()
    assert form.file == str(lib / "lora28.safetensors") and form.out == ""
    assert form.source_blocks == AUTOMATIC  # it was about the file before
    assert all("lora40.safetensors" in text for text in answers.asked) and len(answers.asked) == 2


def test_the_same_file_again_keeps_what_was_chosen(
    scanned: MainWindow, tmp_path: Path, answers: Answers
) -> None:
    send(scanned, "lora28")
    page = convert_page_of(scanned)
    page.fields.blocks_combo.select("52")
    page.fields.source_combo.select("40")
    page.fields.output.set_path(str(tmp_path / "out.safetensors"))
    settle(page)
    before = page.fields.current_form()

    send(scanned, "lora28")

    assert page.fields.current_form() == before and answers.asked == []


def test_without_a_file_the_generation_chosen_by_hand_goes_away(
    scanned: MainWindow, answers: Answers
) -> None:
    page = convert_page_of(scanned)
    page.fields.source_combo.select("40")

    send(scanned, "lora28")

    assert page.fields.current_form().source_blocks == AUTOMATIC and answers.asked == []


def test_the_buttons_have_their_card(scanned: MainWindow) -> None:
    buttons = library_page(scanned).action_bar.send_bar.findChildren(HelpButton)

    assert "library.limit.send" in [button.key() for button in buttons]
