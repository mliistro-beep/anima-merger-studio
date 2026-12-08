"""The Pictures tab of the Library detail, filled by a real scan: a picture beside the file, a
training sample and an image of this app, with thumbnails, details and the system viewer."""

from pathlib import Path

from PySide6.QtCore import QUrl
from pytestqt.qtbot import QtBot

from tests.unit.picture_helpers import merger_texts, write_png

from .conftest import MakeWindow
from .library_helpers import scanned_window, select


def _captions(tab: object) -> list[str]:
    pictures = tab.picture_list  # type: ignore[attr-defined]
    return [pictures.item(row).text() for row in range(pictures.count())]


def test_the_pictures_of_an_epoch_and_of_the_training_are_shown(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    acl = tmp_path / "loras" / "acl"
    write_png(acl / "acl.preview.png")
    write_png(acl / "sample" / "acl_e000001_00_20261122083834_42.png")
    made = write_png(
        tmp_path / "datadir" / "generated" / "a.png",
        merger_texts({"acl.safetensors": None}, prompt="1girl, smile"),
    )
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    tab = page.detail.pictures_tab
    opened: list[QUrl] = []

    def open_url(url: QUrl) -> bool:
        opened.append(url)
        return True

    tab._open_url = open_url

    select(page, "acl")

    assert _captions(tab) == ["Beside the file", "Made by Anima Merger Studio"]
    assert tab.note_label.text() == "2 pictures."
    qtbot.waitUntil(lambda: not tab.is_loading(), timeout=10_000)
    assert not tab.picture_list.item(0).icon().isNull()

    tab.picture_list.setCurrentRow(1)
    assert "same file name: it is probably this file" in tab.details_label.text()
    assert "Prompt: 1girl, smile" in tab.details_label.text()
    tab.picture_list.itemActivated.emit(tab.picture_list.item(1))
    assert opened == [QUrl.fromLocalFile(str(made))]

    tab.all_check.setChecked(True)
    assert _captions(tab)[1] == "Sample of epoch 1\nacl-000001.safetensors"
    assert len(_captions(tab)) == 3


def test_a_picture_gone_since_the_scan_says_what_to_do(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    picture = write_png(tmp_path / "loras" / "acl" / "acl.png")
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    tab = page.detail.pictures_tab
    tab._open_url = lambda url: True
    select(page, "acl")
    picture.unlink()

    tab.picture_list.itemActivated.emit(tab.picture_list.item(0))

    assert "could not be opened" in tab.details_label.text()
    assert "press Scan" in tab.details_label.text()


def test_an_epoch_without_pictures_points_to_the_whole_training(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    write_png(tmp_path / "loras" / "acl" / "sample" / "acl_e000001_00_20261122083834_42.png")
    _, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    tab = page.detail.pictures_tab

    select(page, "acl")

    assert _captions(tab) == []
    assert tab.note_label.text().startswith("No picture for this epoch; 1 for the whole")


def test_use_in_the_preview_fills_the_preview_page_with_the_picture(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    from anima_merger.ui.preview_page import PreviewPage

    write_png(
        tmp_path / "datadir" / "generated" / "a.png",
        merger_texts({"acl.safetensors": None}, prompt="1girl, smile"),
    )
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    tab = page.detail.pictures_tab
    select(page, "acl")
    assert not tab.preview_button.isEnabled()  # nothing selected yet

    tab.picture_list.setCurrentRow(0)
    tab.preview_button.click()

    preview = window.stack.currentWidget()
    assert isinstance(preview, PreviewPage)
    qtbot.waitUntil(lambda: not preview.is_reading_picture(), timeout=10_000)
    form = preview.fields.current_form()
    assert form.prompt == "1girl, smile"
    # acl.safetensors is in the Library: found there by its name
    assert [Path(row.path).name for row in form.loras] == ["acl.safetensors"]
    assert "Found by their name only" in preview.fields.picture_label.text()
