"""The folders of the LoRA Library in the settings: full paths, no duplicates, bounded."""

import json
from pathlib import Path

import pytest

from anima_merger.runtime.settings import (
    CIVITAI_CHOICES,
    MAX_LIBRARY_DIRS,
    SETTINGS_VERSION,
    InvalidSettings,
    Settings,
    SettingsError,
    load_settings,
    save_settings,
    with_civitai_sites,
    with_library_dir,
    without_library_dir,
)


def test_no_library_folder_by_default_and_an_old_file_stays_valid(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"version": SETTINGS_VERSION}), encoding="utf-8")
    assert load_settings(target).library_dirs == ()


def test_the_folders_are_saved_and_read_back_normalised(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    save_settings(target, Settings(library_dirs=(Path("/loras/a/../b"), Path("/x"))))
    assert load_settings(target).library_dirs == (Path("/loras/b"), Path("/x"))


@pytest.mark.parametrize(
    "value",
    [["relative"], ["/a", "/a"], ["/a", "/a/"], ["/" + "x" * 5000], ["/a​"], "/a"],
)
def test_wrong_folders_are_refused(tmp_path: Path, value: object) -> None:
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"version": 1, "library_dirs": value}), encoding="utf-8")
    with pytest.raises(InvalidSettings, match="library_dirs"):
        load_settings(target)


def test_a_folder_is_added_once_after_the_others() -> None:
    settings = with_library_dir(Settings(library_dirs=(Path("/a"),)), Path("/b/./c"))
    assert settings.library_dirs == (Path("/a"), Path("/b/c"))
    assert with_library_dir(settings, Path("/a/")) == settings


def test_a_relative_folder_is_an_error_that_says_what_to_do() -> None:
    with pytest.raises(SettingsError, match="full path"):
        with_library_dir(Settings(), Path("loras"))


def test_one_folder_too_many_is_an_error_that_says_what_to_do() -> None:
    full = Settings(library_dirs=tuple(Path(f"/d{n}") for n in range(MAX_LIBRARY_DIRS)))
    with pytest.raises(SettingsError, match="Remove"):
        with_library_dir(full, Path("/one-more"))


def test_a_folder_is_removed_and_an_unknown_one_changes_nothing() -> None:
    settings = Settings(library_dirs=(Path("/a"), Path("/b")))
    assert without_library_dir(settings, Path("/a/")).library_dirs == (Path("/b"),)
    assert without_library_dir(settings, Path("/zzz")) == settings


def test_civitai_is_off_by_default_and_each_choice_is_kept(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"version": SETTINGS_VERSION}), encoding="utf-8")
    assert load_settings(target).civitai_sites == "off"
    for choice in CIVITAI_CHOICES:
        save_settings(target, with_civitai_sites(Settings(), choice))
        assert load_settings(target).civitai_sites == choice


def test_an_unknown_civitai_choice_is_refused(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"version": 1, "civitai_sites": "org"}), encoding="utf-8")
    with pytest.raises(InvalidSettings, match="civitai_sites"):
        load_settings(target)


def test_civitai_images_are_on_up_to_pg13_by_default(tmp_path: Path) -> None:
    from anima_merger.runtime.settings import IMAGE_LEVELS

    target = tmp_path / "settings.json"
    target.write_text(json.dumps({"version": SETTINGS_VERSION}), encoding="utf-8")
    settings = load_settings(target)
    assert settings.civitai_images and settings.civitai_image_limit == "PG-13"
    assert not settings.civitai_adult
    assert IMAGE_LEVELS == {"PG": 1, "PG-13": 2, "R": 4, "X": 8, "XXX": 16}


@pytest.mark.parametrize("limit", ["R", "X", "XXX"])
def test_an_adult_limit_needs_the_adult_levels_unlocked(limit: str) -> None:
    with pytest.raises(ValueError, match="adult"):
        Settings.model_validate({"civitai_image_limit": limit})
    assert (
        Settings.model_validate(
            {"civitai_image_limit": limit, "civitai_adult": True}
        ).civitai_image_limit
        == limit
    )


def test_locking_the_adult_levels_brings_the_limit_back_to_pg13() -> None:
    from anima_merger.runtime.settings import with_civitai_images

    adult = with_civitai_images(Settings(), limit="XXX", adult=True)
    assert (adult.civitai_image_limit, adult.civitai_adult) == ("XXX", True)
    locked = with_civitai_images(adult, adult=False)
    assert (locked.civitai_image_limit, locked.civitai_adult) == ("PG-13", False)
    low = with_civitai_images(Settings(), limit="PG", adult=False, on=False)
    assert (low.civitai_image_limit, low.civitai_images) == ("PG", False)
    with pytest.raises(InvalidSettings):
        with_civitai_images(Settings(), limit="R")
