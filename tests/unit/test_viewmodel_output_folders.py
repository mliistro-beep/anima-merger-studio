"""The folders the output files are proposed in: saved, warned about and used by Browse."""

import json
from pathlib import Path

import pytest

from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.settings import Settings, load_settings, save_settings
from anima_merger.viewmodel.output_folders import (
    OutputFolderRefused,
    OutputKind,
    folder_note,
    kind_of_converted,
    output_start,
    save_output_folder,
)

KINDS = list(OutputKind)


@pytest.fixture
def settings_path(tmp_path: Path) -> Path:
    return tmp_path / "config" / "settings.json"


def test_no_folder_by_default_and_an_old_file_stays_valid(settings_path: Path) -> None:
    settings_path.parent.mkdir()
    settings_path.write_text(json.dumps({"version": 1}), encoding="utf-8")

    settings = load_settings(settings_path)

    assert settings.checkpoint_output_dir is None and settings.lora_output_dir is None


@pytest.mark.parametrize("kind", KINDS)
def test_a_folder_is_saved_alone_and_an_empty_text_takes_it_away(
    settings_path: Path, tmp_path: Path, kind: OutputKind
) -> None:
    save_settings(settings_path, Settings(gpu_index=1))
    folder = tmp_path / "out"
    folder.mkdir()

    saved = save_output_folder(settings_path, kind, f" {folder}/../out/ ")

    assert saved.folder_of(kind) == folder and saved.settings.gpu_index == 1
    other = next(item for item in KINDS if item is not kind)
    assert saved.folder_of(other) is None
    assert load_settings(settings_path) == saved.settings
    assert save_output_folder(settings_path, kind, "  ").folder_of(kind) is None


def test_a_folder_that_is_not_there_is_refused_and_nothing_is_saved(
    settings_path: Path, tmp_path: Path
) -> None:
    (tmp_path / "file").write_text("x", encoding="utf-8")
    for text in (str(tmp_path / "gone"), str(tmp_path / "file")):
        with pytest.raises(OutputFolderRefused, match="not saved"):
            save_output_folder(settings_path, OutputKind.LORA, text)
    with pytest.raises(OutputFolderRefused, match="full path"):
        save_output_folder(settings_path, OutputKind.LORA, "loras")
    assert not settings_path.exists()


def test_browse_starts_in_the_folder_chosen_for_the_kind(
    settings_path: Path, tmp_path: Path
) -> None:
    save_settings(settings_path, Settings(lora_output_dir=tmp_path))

    lora = output_start(settings_path, lambda: OutputKind.LORA, lambda: "/in/a.safetensors")
    checkpoint = output_start(
        settings_path, lambda: OutputKind.CHECKPOINT, lambda: "/in/a.safetensors"
    )
    unknown = output_start(settings_path, lambda: None, lambda: "/in/a.safetensors")

    assert lora() == str(tmp_path)
    assert checkpoint() == unknown() == "/in/a.safetensors"


def test_browse_follows_a_change_of_the_settings_and_falls_back_to_the_input(
    settings_path: Path, tmp_path: Path
) -> None:
    folder = tmp_path / "out"
    folder.mkdir()
    start = output_start(settings_path, lambda: OutputKind.LORA, lambda: "/in/a.safetensors")
    assert start() == "/in/a.safetensors"

    save_output_folder(settings_path, OutputKind.LORA, str(folder))
    assert start() == str(folder)

    folder.rmdir()  # a disk not connected now
    assert start() == "/in/a.safetensors"
    settings_path.write_text("not json", encoding="utf-8")
    assert start() == "/in/a.safetensors"


@pytest.mark.parametrize(
    ("is_lora", "remap", "kind"),
    [
        (True, False, OutputKind.LORA),
        (False, False, OutputKind.CHECKPOINT),
        (None, True, OutputKind.LORA),  # only LoRAs are remapped
        (None, False, None),
    ],
)
def test_the_kind_of_a_converted_file(
    is_lora: bool | None, remap: bool, kind: OutputKind | None
) -> None:
    assert kind_of_converted(is_lora=is_lora, remap=remap) is kind


def test_the_note_warns_about_a_missing_a_cache_and_a_temporary_folder(tmp_path: Path) -> None:
    home = Path("/home/me")
    cache = tmp_path / ".cache"
    cache.mkdir()

    def note(folder: Path | None, env: dict[str, str] | None = None) -> str:
        return folder_note(folder, "linux", env or {}, home)

    assert note(None) == ""
    assert "not there now" in note(Path("/nowhere/at/all"))
    assert "cache" in note(cache)
    # /usr is always there, and in no cache, wherever the tests keep their own files
    assert "temporary" in note(Path("/usr"), {"TMPDIR": "/usr"})
    assert note(Path("/usr")) == ""


def test_a_settings_file_that_cannot_be_read_is_never_replaced(settings_path: Path) -> None:
    settings_path.parent.mkdir()
    settings_path.write_text("not json", encoding="utf-8")

    with pytest.raises(AnimaMergerError):
        save_output_folder(settings_path, OutputKind.LORA, "")

    assert settings_path.read_text(encoding="utf-8") == "not json"
