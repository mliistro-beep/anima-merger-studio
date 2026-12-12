"""The Preview page takes the trigger words of the LoRA Library first."""

import json
from pathlib import Path

import pytest

from anima_merger.library.index_file import save_index
from anima_merger.library.model import LibraryIndex, UserData
from anima_merger.runtime.settings import Settings, save_settings
from anima_merger.viewmodel.preview_triggers import (
    FoundTriggers,
    LibraryUnreadable,
    found_triggers,
    library_triggers,
)
from tests.st_files import write_safetensors
from tests.unit.library_index_helpers import facts, file_record, run_record

TENSORS = {"lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight": ("F32", (4, 8))}
TAGS = json.dumps({"10_acl": {"acl": 10, "solo": 10}})


@pytest.fixture
def lib(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """The settings file and a LoRA in a Library folder; the index is written by each test."""
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(tmp_path / "data"))
    folder = tmp_path / "loras" / "acl"
    folder.mkdir(parents=True)
    lora = write_safetensors(folder / "acl.safetensors", TENSORS, {"ss_tag_frequency": TAGS})
    settings = tmp_path / "settings.json"
    save_settings(settings, Settings(library_dirs=(tmp_path / "loras",)))
    return settings, lora


def index_with(tmp_path: Path, lora: Path, **parts: object) -> None:
    files = (facts(str(lora)),)
    save_index(tmp_path / "data" / "library.json", LibraryIndex(files=files, **parts))


def test_the_words_of_the_training_come_first(tmp_path: Path, lib: tuple[Path, Path]) -> None:
    settings, lora = lib
    data = UserData(triggers=("alice", "red hair"))
    index_with(tmp_path, lora, runs=(run_record(str(lora.parent), data=data),))

    assert library_triggers(str(lora), settings) == ("alice", "red hair")
    assert found_triggers(str(lora), settings) == FoundTriggers(("alice", "red hair"), True)


def test_the_words_of_the_file_win_and_none_is_a_choice(
    tmp_path: Path, lib: tuple[Path, Path]
) -> None:
    settings, lora = lib
    run_data = UserData(triggers=("alice",))
    index_with(
        tmp_path,
        lora,
        runs=(run_record(str(lora.parent), data=run_data),),
        file_data=(file_record(str(lora), UserData(triggers=())),),
    )

    assert found_triggers(str(lora), settings) == FoundTriggers((), True)


def test_without_words_of_the_user_the_file_proposes_them(
    tmp_path: Path, lib: tuple[Path, Path]
) -> None:
    settings, lora = lib
    index_with(tmp_path, lora, runs=(run_record(str(lora.parent), data=UserData(note="x")),))

    assert library_triggers(str(lora), settings) is None
    assert found_triggers(str(lora), settings) == FoundTriggers(("acl",), False)


def test_a_file_reached_through_a_link_is_found(tmp_path: Path, lib: tuple[Path, Path]) -> None:
    settings, lora = lib
    index_with(tmp_path, lora, runs=(run_record(str(lora.parent), data=UserData(triggers=("a",))),))
    link = tmp_path / "link"
    link.symlink_to(lora.parent, target_is_directory=True)

    assert library_triggers(str(link / lora.name), settings) == ("a",)


def test_no_library_means_no_words_of_it(
    tmp_path: Path, lib: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, lora = lib
    assert library_triggers("  ", settings) is None
    assert library_triggers(str(lora), settings) is None  # no index yet
    assert library_triggers(str(tmp_path / "other.safetensors"), settings) is None
    save_settings(settings, Settings())
    index_with(tmp_path, lora, runs=(run_record(str(lora.parent), data=UserData(triggers=("a",))),))
    assert library_triggers(str(lora), settings) is None  # no folders: not in the Library


def test_an_unreadable_library_is_said_and_the_file_proposes(
    tmp_path: Path, lib: tuple[Path, Path]
) -> None:
    settings, lora = lib
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "library.json").write_text("{nope", encoding="utf-8")

    with pytest.raises(LibraryUnreadable):
        library_triggers(str(lora), settings)
    assert found_triggers(str(lora), settings) == FoundTriggers(("acl",), False, True)


def test_a_path_that_cannot_be_resolved_is_not_in_the_library(
    tmp_path: Path, lib: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings, lora = lib
    index_with(tmp_path, lora, runs=(run_record(str(lora.parent), data=UserData(triggers=("a",))),))

    def loop(self: Path, strict: bool = False) -> Path:
        raise RuntimeError("symlink loop")

    monkeypatch.setattr(Path, "resolve", loop)
    assert library_triggers(str(tmp_path / "x" / lora.name), settings) is None
