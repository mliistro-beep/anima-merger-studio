"""Looking for model files the user already has, by name, in a few known folders."""

from pathlib import Path

import pytest

from anima_merger.runtime import model_search
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_search import find_candidates, search_roots
from anima_merger.runtime.paths import RuntimePaths

TINY = CatalogModel("tiny", "Tiny model", "tiny.safetensors", 4, "ab" * 32)


def put(folder: Path, content: bytes = b"1234", name: str = "tiny.safetensors") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return path


def test_the_known_folders_are_the_apps_own_and_those_of_other_apps() -> None:
    home = Path("/home/someone")
    paths = RuntimePaths(Path("/big/data"))

    roots = search_roots(paths, "linux", {}, home)

    assert roots == (
        Path("/big/data/models"),
        home / ".local/share/anima-trainer/models/anima",
        home / ".local/share/krita/ai_diffusion/server/models",
        home / "ComfyUI/models",
    )


def test_the_known_folders_follow_the_xdg_data_folder() -> None:
    roots = search_roots(
        RuntimePaths(Path("/big/data")), "linux", {"XDG_DATA_HOME": "/x"}, Path("/home/someone")
    )

    assert Path("/x/krita/ai_diffusion/server/models") in roots


def test_the_folders_of_other_apps_are_those_of_the_system_with_data_in_the_app_folder() -> None:
    env = {"ANIMA_MERGER_HOME": "/opt/app"}
    roots = search_roots(RuntimePaths(Path("/opt/app/data")), "linux", env, Path("/home/someone"))

    assert Path("/home/someone/.local/share/krita/ai_diffusion/server/models") in roots


def test_a_file_with_the_name_and_the_size_is_found_in_a_root_and_its_subfolders(
    tmp_path: Path,
) -> None:
    first = put(tmp_path / "a")
    second = put(tmp_path / "b" / "vae")

    assert find_candidates(TINY, (tmp_path / "a", tmp_path / "b", tmp_path / "none")) == (
        first,
        second,
    )


def test_a_file_of_another_size_or_name_is_not_a_candidate(tmp_path: Path) -> None:
    put(tmp_path / "a", b"12345")
    put(tmp_path / "b", name="other.safetensors")
    (tmp_path / "c" / "tiny.safetensors").mkdir(parents=True)

    assert find_candidates(TINY, (tmp_path / "a", tmp_path / "b", tmp_path / "c")) == ()


def test_the_same_file_reached_twice_is_listed_once(tmp_path: Path) -> None:
    real = put(tmp_path / "a")
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "tiny.safetensors").symlink_to(real)

    assert find_candidates(TINY, (tmp_path / "a", tmp_path / "b", tmp_path / "a")) == (real,)


def test_only_one_level_of_subfolders_is_looked_at(tmp_path: Path) -> None:
    put(tmp_path / "a" / "deep" / "deeper")

    assert find_candidates(TINY, (tmp_path / "a",)) == ()


def test_a_folder_that_cannot_be_listed_is_skipped(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")

    assert find_candidates(TINY, (blocker,)) == ()


def test_a_linked_subfolder_is_looked_at_and_its_file_keeps_the_path_it_was_found_at(
    tmp_path: Path,
) -> None:
    put(tmp_path / "elsewhere")
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "vae").symlink_to(tmp_path / "elsewhere")

    assert find_candidates(TINY, (tmp_path / "a",)) == (
        tmp_path / "a" / "vae" / "tiny.safetensors",
    )


def test_only_the_first_subfolders_of_a_huge_folder_are_looked_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(model_search, "_MAX_SUBFOLDERS", 2)
    for name in ("a", "b", "c"):
        put(tmp_path / name)

    # Which two is up to the file system: the cut comes before the sort, to bound the work.
    assert len(find_candidates(TINY, (tmp_path,))) == 2


def test_a_path_that_cannot_be_resolved_is_compared_as_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(self: Path, strict: bool = False) -> Path:
        raise OSError("loop")

    monkeypatch.setattr(Path, "resolve", refuse)

    assert model_search.real_path(Path("/m/x.safetensors")) == Path("/m/x.safetensors")


def test_a_file_whose_real_path_cannot_be_read_is_still_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = put(tmp_path / "models")

    def refuse(self: Path, strict: bool = False) -> Path:
        raise RuntimeError("the folder went away")

    monkeypatch.setattr(Path, "resolve", refuse)

    assert find_candidates(TINY, (tmp_path / "models",)) == (path,)
