"""Where Browse of the Output file opens (M4.10g2, idea 3).

With an empty field the save window used to open in the last folder the system window
remembered, so in a screen test a checkpoint was saved among the LoRAs. Now it opens in the folder
of the input file of the same kind as the output; Extract has none (its inputs are checkpoints,
its output a LoRA) and keeps the old behaviour.
"""

from collections.abc import Callable
from pathlib import Path

import pytest
from PySide6.QtWidgets import QFileDialog, QWidget

from anima_merger.ui.main_window import MainWindow
from anima_merger.ui.widgets.model_picker import ModelPicker
from anima_merger.ui.widgets.path_picker import PathPicker


def merge_reference(page: QWidget) -> ModelPicker:
    return page.fields.pickers[0]  # type: ignore[attr-defined, no-any-return]


def bake_reference(page: QWidget) -> ModelPicker:
    return page.fields.checkpoint  # type: ignore[attr-defined, no-any-return]


def lora_merge_reference(page: QWidget) -> ModelPicker:
    lora_list = page.fields.lora_list  # type: ignore[attr-defined]
    if not lora_list.pickers():
        lora_list.add_button.click()
    return lora_list.pickers()[0]  # type: ignore[no-any-return]


def lora_resize_reference(page: QWidget) -> ModelPicker:
    return page.fields.lora  # type: ignore[attr-defined, no-any-return]


def compat_fix_reference(page: QWidget) -> ModelPicker:
    return page.fields.fix  # type: ignore[attr-defined, no-any-return]


def convert_reference(page: QWidget) -> ModelPicker:
    return page.fields.file  # type: ignore[attr-defined, no-any-return]


REFERENCES: dict[str, Callable[[QWidget], ModelPicker]] = {
    "merge": merge_reference,
    "bake": bake_reference,
    "lora-merge": lora_merge_reference,
    "lora-resize": lora_resize_reference,
    "compat-fix": compat_fix_reference,
    "convert": convert_reference,
}


@pytest.fixture
def starts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The folder each save window was asked to open in; the window gives back no file."""
    seen: list[str] = []

    def fake(
        _parent: object, _caption: str, start: str, *_args: object, **_kw: object
    ) -> tuple[str, str]:
        seen.append(start)
        return "", ""

    monkeypatch.setattr(QFileDialog, "getSaveFileName", fake)
    return seen


def page_of(window: MainWindow, key: str) -> QWidget:
    window.show_page(key)
    page = window.stack.currentWidget()
    assert page is not None
    return page


def output_of(page: QWidget) -> PathPicker:
    return page.fields.output  # type: ignore[attr-defined, no-any-return]


@pytest.mark.parametrize("key", list(REFERENCES))
def test_an_empty_output_opens_in_the_folder_of_the_input_of_the_same_kind(
    window: MainWindow, key: str, tmp_path: Path, starts: list[str]
) -> None:
    folder = tmp_path / "models"
    folder.mkdir()
    page = page_of(window, key)
    REFERENCES[key](page).set_path(str(folder / "input.safetensors"))

    output_of(page).browse_button.click()

    assert starts == [str(folder)]


@pytest.mark.parametrize("key", list(REFERENCES))
def test_without_an_input_the_window_keeps_its_own_folder(
    window: MainWindow, key: str, starts: list[str]
) -> None:
    page = page_of(window, key)
    REFERENCES[key](page)  # the LoRA list gets its empty row

    output_of(page).browse_button.click()

    assert starts == [""]


def test_an_output_already_written_opens_there(
    window: MainWindow, tmp_path: Path, starts: list[str]
) -> None:
    page = page_of(window, "merge")
    merge_reference(page).set_path(str(tmp_path / "a.safetensors"))
    chosen = str(tmp_path / "elsewhere" / "out.safetensors")
    output_of(page).set_path(chosen)

    output_of(page).browse_button.click()

    assert starts == [chosen]


def test_extract_keeps_the_folder_of_the_window(window: MainWindow, starts: list[str]) -> None:
    page = page_of(window, "extract")

    output_of(page).browse_button.click()

    assert starts == [""]


def test_a_home_folder_input_opens_in_that_folder(
    window: MainWindow, tmp_path: Path, starts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "models").mkdir()
    page = page_of(window, "convert")
    convert_reference(page).picker.edit.setText("~/models/a.safetensors")

    output_of(page).browse_button.click()

    assert starts == [str(tmp_path / "models")]


def test_lora_merge_looks_only_at_the_first_row(
    window: MainWindow, tmp_path: Path, starts: list[str]
) -> None:
    page = page_of(window, "lora-merge")
    lora_merge_reference(page)  # the first row, left empty
    page.fields.lora_list.add_button.click()  # type: ignore[attr-defined]
    page.fields.lora_list.pickers()[1].set_path(str(tmp_path / "b.safetensors"))  # type: ignore[attr-defined]

    output_of(page).browse_button.click()

    assert starts == [""]
