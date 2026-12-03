"""The image file Start gives `generate`: the one of the form, or a new name chosen by the page."""

import errno
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import pytest

from anima_merger.cli_generate_context import Context
from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import Settings
from anima_merger.viewmodel.preview_form import DEFAULTS, InvalidPreviewForm, PreviewForm
from anima_merger.viewmodel.preview_output import grid_folder, start_image

NOW = datetime(2026, 11, 26, 10, 30, 0)


def _context(tmp_path: Path, images: Path | None = None) -> Context:
    return Context(Settings(images_dir=images), RuntimePaths(tmp_path / "data"), ())


def _form(*, seed: str = "", out: str = "") -> PreviewForm:
    return PreviewForm(checkpoint="/models/base.safetensors", prompt="1girl", seed=seed, out=out)


def test_the_file_of_the_form_is_used_as_it_is(tmp_path: Path) -> None:
    def unused() -> Context:
        raise AssertionError("the settings are not read")

    assert start_image(_form(out="x/a.png"), load=unused, clock=lambda: NOW) == (
        Path.cwd() / "x" / "a.png"
    )


def test_without_a_file_the_name_is_that_of_generate_in_the_folder_of_the_images(
    tmp_path: Path,
) -> None:
    images = tmp_path / "images"

    path = start_image(_form(seed="7"), load=lambda: _context(tmp_path, images), clock=lambda: NOW)

    assert path.parent == images and path.name.startswith("base_s7_")
    assert images.is_dir()  # made now, so that the command takes the name as given


def test_without_a_folder_in_the_settings_the_generated_folder_is_used(tmp_path: Path) -> None:
    context = _context(tmp_path)

    path = start_image(_form(), load=lambda: context, clock=lambda: NOW)

    assert path.parent == context.paths.generated_dir
    assert path.name.startswith(f"base_s{DEFAULTS.seed}_")


def test_a_taken_name_gets_a_number(tmp_path: Path) -> None:
    images = tmp_path / "images"
    first = start_image(_form(seed="7"), load=lambda: _context(tmp_path, images), clock=lambda: NOW)
    first.write_bytes(b"x")

    second = start_image(
        _form(seed="7"), load=lambda: _context(tmp_path, images), clock=lambda: NOW
    )

    assert second != first and second.stem == f"{first.stem}-2"


def test_settings_that_cannot_be_read_become_a_form_problem(tmp_path: Path) -> None:
    def broken() -> Context:
        raise AnimaMergerError("the settings file is damaged")

    with pytest.raises(InvalidPreviewForm, match="damaged"):
        start_image(_form(), load=broken, clock=lambda: NOW)


def test_a_folder_that_cannot_be_made_says_what_to_do(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_bytes(b"x")

    with pytest.raises(InvalidPreviewForm, match="folder"):
        start_image(_form(), load=lambda: _context(tmp_path, blocker / "images"), clock=lambda: NOW)


def test_a_grid_folder_is_new_and_named_as_grid_names_it(tmp_path: Path) -> None:
    images = tmp_path / "images"

    folder = grid_folder(_form(), load=lambda: _context(tmp_path, images), clock=lambda: NOW)

    assert folder.parent == images and folder.name == "grid_base_20261126-103000"
    assert images.is_dir() and not folder.exists()  # grid makes the folder itself


def test_a_taken_grid_folder_name_gets_a_number(tmp_path: Path) -> None:
    images = tmp_path / "images"
    (images / "grid_base_20261126-103000").mkdir(parents=True)

    folder = grid_folder(_form(), load=lambda: _context(tmp_path, images), clock=lambda: NOW)

    assert folder.name == "grid_base_20261126-103000-2"


def test_a_grid_folder_that_cannot_be_chosen_says_why(tmp_path: Path) -> None:
    def broken() -> Context:
        raise AnimaMergerError("the settings file is damaged")

    with pytest.raises(InvalidPreviewForm, match="damaged"):
        grid_folder(_form(), load=broken, clock=lambda: NOW)


def test_a_folder_for_the_grids_that_cannot_be_made_says_what_to_do(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_bytes(b"x")

    with pytest.raises(InvalidPreviewForm, match="holds the grids"):
        grid_folder(_form(), load=lambda: _context(tmp_path, blocker / "images"), clock=lambda: NOW)


def test_a_block_analysis_gets_a_folder_with_its_own_prefix(tmp_path: Path) -> None:
    images = tmp_path / "images"

    folder = grid_folder(
        _form(), load=lambda: _context(tmp_path, images), clock=lambda: NOW, prefix="blocks"
    )

    assert folder.name == "blocks_base_20261126-103000"


def test_an_exploration_gets_a_folder_named_after_its_merge(tmp_path: Path) -> None:
    images = tmp_path / "images"

    folder = grid_folder(
        _form(),
        load=lambda: _context(tmp_path, images),
        clock=lambda: NOW,
        prefix="explore",
        stem="merge_a",
    )

    assert folder.name == "explore_merge_a_20261126-103000"


@pytest.mark.parametrize("make", [start_image, grid_folder])
def test_a_folder_that_vanishes_under_the_check_is_said_in_the_words_of_the_page(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make: Callable[..., Path]
) -> None:
    def refuse(*_: object, **__: object) -> None:
        raise OSError(errno.EROFS, "Read-only file system")

    monkeypatch.setattr(Path, "mkdir", refuse)

    with pytest.raises(InvalidPreviewForm, match="Read-only"):
        make(_form(), load=lambda: _context(tmp_path, tmp_path / "images"), clock=lambda: NOW)
