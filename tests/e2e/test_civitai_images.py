"""The images of Civitai in the window (M5r6b): the choices in Settings, saved at once, the adult
levels behind a confirmed warning, and the images shown in the Library and as cover. No request
reaches Civitai: the answer and the image files are written by the test."""

from pathlib import Path

from pytestqt.qtbot import QtBot

from anima_merger.core.hashing import sha256_of_file
from anima_merger.library.civitai_images import image_name, images_dir_of
from anima_merger.library.index_file import load_index, save_index
from anima_merger.library.model import CivitaiFacts, CivitaiImage
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import load_settings
from anima_merger.ui.library_pictures_tab import LibraryPicturesTab
from tests.unit.picture_helpers import write_png

from .conftest import MakeWindow
from .library_helpers import index_file, scanned_window, select, settings_page, wait_idle

IMAGES = (
    CivitaiImage(url="https://image.civitai.com/k/a/width=450/0.jpeg", level=1),
    CivitaiImage(url="https://image.civitai.com/k/b/width=450/1.jpeg", level=8),
)


def shown(tab: LibraryPicturesTab) -> list[str]:
    return [tab.picture_list.item(row).text() for row in range(tab.picture_list.count())]


def _images_for_acl(tmp_path: Path) -> Path:
    """Write the answer of Civitai about `acl` and its two saved images; their folder."""
    path = index_file(tmp_path)
    index = load_index(path)
    acl = next(item for item in index.files if item.path.name == "acl.safetensors")
    sha = sha256_of_file(acl.path)
    answer = CivitaiFacts(sha256=sha, site="com", checked_at_ns=1, found=True, images=IMAGES)
    files = tuple(
        item.model_copy(update={"sha256": sha}) if item == acl else item for item in index.files
    )
    save_index(path, index.model_copy(update={"files": files, "civitai": (answer,)}))
    folder = images_dir_of(RuntimePaths(path.parent).civitai_images_dir, sha)
    for position, image in enumerate(IMAGES):
        write_png(folder / image_name("com", position, image, "png"))
    return folder


def test_the_choices_are_on_up_to_pg13_and_saved_at_once(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path
) -> None:
    box = settings_page(make_window()).civitai_images_box

    assert box.on_box.isChecked() and box.limit() == "PG-13" and not box.adult_box.isChecked()
    assert [box.is_limit_enabled(name) for name in ("PG", "PG-13", "R", "X", "XXX")] == [
        True,
        True,
        False,
        False,
        False,
    ]
    box.choose_limit("PG")
    assert load_settings(settings_path).civitai_image_limit == "PG"
    box.on_box.setChecked(False)
    assert not load_settings(settings_path).civitai_images and not box.limit_combo.isEnabled()


def test_the_adult_levels_need_a_confirmed_warning(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path
) -> None:
    box = settings_page(make_window()).civitai_images_box
    asked: list[str] = []

    def refuse(text: str) -> bool:
        asked.append(text)
        return False

    box.confirm = refuse
    box.adult_box.setChecked(True)
    assert not box.adult_box.isChecked() and not load_settings(settings_path).civitai_adult
    assert "adult" in asked[0] and "18" in asked[0]

    box.confirm = lambda text: True
    box.adult_box.setChecked(True)
    assert load_settings(settings_path).civitai_adult and box.is_limit_enabled("XXX")
    box.choose_limit("XXX")
    assert load_settings(settings_path).civitai_image_limit == "XXX"

    box.adult_box.setChecked(False)
    saved = load_settings(settings_path)
    assert (saved.civitai_image_limit, saved.civitai_adult) == ("PG-13", False)
    assert box.limit() == "PG-13" and not box.is_limit_enabled("R")


def test_the_images_are_shown_in_the_library_and_deleted_above_a_lower_limit(
    make_window: MakeWindow, qtbot: QtBot, settings_path: Path, tmp_path: Path
) -> None:
    window, page, _ = scanned_window(make_window, qtbot, settings_path, tmp_path)
    folder = _images_for_acl(tmp_path)
    box = settings_page(window).civitai_images_box
    box.confirm = lambda text: True
    box.adult_box.setChecked(True)
    box.choose_limit("X")
    page.refresh()
    wait_idle(qtbot, page)
    select(page, "acl")
    tab = page.detail.pictures_tab

    captions = shown(tab)
    assert captions[:2] == [
        "From Civitai (civitai.com), level PG",
        "From Civitai (civitai.com), level X",
    ]
    assert page.detail.cover_caption.text().startswith("Automatic cover: From Civitai")

    box.adult_box.setChecked(False)
    qtbot.waitUntil(lambda: "1 image deleted" in box.message_label.text(), timeout=10_000)
    assert len(list(folder.iterdir())) == 1
    wait_idle(qtbot, page)
    select(page, "acl")
    assert shown(tab) == ["From Civitai (civitai.com), level PG"]
