"""The block weight presets of the user: exact weights by name, read as untrusted input."""

import json
from pathlib import Path

import pytest

from anima_merger.runtime.weight_presets import (
    MAX_SAVED_PRESETS,
    SavedPreset,
    SavedPresets,
    WeightPresetError,
    delete_preset,
    load_presets,
    new_preset,
    save_preset,
    weight_presets_path,
)

TEXT = "global=0.5, blocks.0-13=0.2, mlp=0.8"


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return weight_presets_path(tmp_path / "config" / "settings.json")


def test_no_file_is_no_preset(path: Path) -> None:
    assert load_presets(path) == SavedPresets()


def test_a_preset_keeps_the_exact_text_and_its_block_count(path: Path) -> None:
    save_preset(path, new_preset("  My style ", 40, TEXT))

    found = load_presets(path).named("my STYLE")

    assert found == SavedPreset(name="My style", block_count=40, weights=TEXT)
    assert path.stat().st_mode & 0o077 == 0


def test_the_same_name_replaces_in_place_and_delete_takes_one_away(path: Path) -> None:
    for name in ("one", "two"):
        save_preset(path, new_preset(name, 28, "global=0.1"))

    save_preset(path, new_preset("ONE", 52, "global=0.9"))
    assert [(p.name, p.block_count) for p in load_presets(path).presets] == [
        ("ONE", 52),
        ("two", 28),
    ]

    delete_preset(path, "one")
    assert [p.name for p in load_presets(path).presets] == ["two"]
    before = path.stat().st_ino
    delete_preset(path, "gone")
    assert path.stat().st_ino == before


@pytest.mark.parametrize("name", ["", "   ", "x" * 61, "a‮b", "a\nb", "flat", "Central_Blocks"])
def test_a_name_that_cannot_be_used_is_refused(name: str) -> None:
    with pytest.raises(WeightPresetError, match="not saved"):
        new_preset(name, 28, TEXT)


def test_weights_that_do_not_fit_the_blocks_are_refused() -> None:
    with pytest.raises(WeightPresetError, match="not saved"):
        new_preset("mine", 28, "blocks.39=0.5")


def test_there_is_a_limit_and_a_full_list_can_still_be_changed(path: Path) -> None:
    path.parent.mkdir()
    full = [{"name": f"p{n}", "block_count": 28, "weights": "1"} for n in range(MAX_SAVED_PRESETS)]
    path.write_text(json.dumps({"version": 1, "presets": full}), encoding="utf-8")

    with pytest.raises(WeightPresetError, match="the most the app keeps"):
        save_preset(path, new_preset("one more", 28, TEXT))
    save_preset(path, new_preset("p3", 28, TEXT))

    assert len(load_presets(path).presets) == MAX_SAVED_PRESETS


ITEM = '{"name": "a", "block_count": 28, "weights": "1"}'


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        '{"version": 2}',
        f'{{"version": 1, "presets": [{ITEM}, {ITEM}]}}',
        '{"version": 1, "presets": [{"name": "a", "block_count": 30, "weights": "1"}]}',
        '{"version": 1, "presets": [{"name": "a", "block_count": 28, "weights": ""}]}',
        " " * 5_000_000,
    ],
)
def test_a_damaged_file_is_told_and_never_replaced(path: Path, text: str) -> None:
    path.parent.mkdir()
    path.write_text(text, encoding="utf-8")

    with pytest.raises(WeightPresetError, match="rename it"):
        load_presets(path)
    with pytest.raises(WeightPresetError):
        save_preset(path, new_preset("mine", 28, TEXT))
    with pytest.raises(WeightPresetError):
        delete_preset(path, "a")

    assert path.read_text(encoding="utf-8") == text


def test_a_saved_name_the_app_took_later_does_not_damage_the_file(path: Path) -> None:
    path.parent.mkdir()
    path.write_text(
        '{"version": 1, "presets": [{"name": "flat", "block_count": 28, "weights": "1"}]}',
        encoding="utf-8",
    )

    assert load_presets(path).named("flat") is not None
    assert delete_preset(path, "flat").presets == ()


def test_a_folder_in_its_place_is_told(path: Path) -> None:
    path.mkdir(parents=True)

    with pytest.raises(WeightPresetError, match="could not be read"):
        load_presets(path)
