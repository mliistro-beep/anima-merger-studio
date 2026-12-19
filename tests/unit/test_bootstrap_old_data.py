"""The data of a version that kept them in the folders of the system: found, copied, removed."""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from anima_merger.bootstrap import old_data
from anima_merger.bootstrap.old_data import (
    CONFIG_ITEMS,
    DATA_ITEMS,
    OldDataError,
    copy_old_data,
    find_old_data,
    links_into,
    mark_skipped,
    question_due,
    remove_old_data,
    tool_caches,
    was_copied,
)
from anima_merger.history.journal import JOURNAL_FILE_NAME
from anima_merger.library.index_file import INDEX_FILE_NAME
from anima_merger.runtime.data_dir import SETTINGS_FILE_NAME, WINDOW_STATE_FILE_NAME
from anima_merger.runtime.recent_files import RECENT_FILE_NAME
from anima_merger.runtime.weight_presets import PRESETS_FILE_NAME

ENV: dict[str, str] = {}


def old_root(home: Path) -> Path:
    return home / ".local" / "share" / "anima-merger-studio"


def old_config(home: Path) -> Path:
    return home / ".config" / "anima-merger-studio"


def new_root(home: Path) -> Path:
    return home / "app" / "data"


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def an_old_install(home: Path) -> None:
    """The folders of an earlier version: data, settings, and what is never copied."""
    root = old_root(home)
    picture = root / "library" / "civitai-images" / "7495" / "a.png"
    picture.parent.mkdir(parents=True)
    picture.write_bytes(b"png")
    write_json(root / "library.json", {"loras": [{"cover": str(picture), "name": "x"}]})
    line = json.dumps({"v": 1, "entry": {"output": str(root / "models" / "m.safetensors")}})
    (root / "history.jsonl").write_text(line + "\nnot json\n", encoding="utf-8")
    (root / "logs").mkdir()
    (root / "logs" / "setup.log").write_text("log", encoding="utf-8")
    for skipped in ("venv", "sd-scripts", "markers", "work", "cache"):
        (root / skipped).mkdir()
        (root / skipped / "file").write_text("x", encoding="utf-8")
    (root / "library.json.lock").write_text("", encoding="utf-8")
    config = old_config(home)
    write_json(config / "settings.json", {"data_dir": None, "library_dirs": ["/loras"]})
    write_json(config / "recent.json", {"files": [str(root / "models" / "m.safetensors")]})
    (config / "window.ini").write_text("[w]\n", encoding="utf-8")


def test_the_names_are_the_names_the_app_uses() -> None:
    assert INDEX_FILE_NAME in DATA_ITEMS
    assert JOURNAL_FILE_NAME in DATA_ITEMS
    expected = {RECENT_FILE_NAME, PRESETS_FILE_NAME, WINDOW_STATE_FILE_NAME, SETTINGS_FILE_NAME}
    assert set(CONFIG_ITEMS) == expected


def test_the_settings_are_copied_last_so_they_say_the_copy_is_complete() -> None:
    assert CONFIG_ITEMS[-1] == SETTINGS_FILE_NAME


def test_no_old_folder_means_nothing_found(tmp_path: Path) -> None:
    old = find_old_data("linux", ENV, tmp_path)

    assert not old.found
    assert not question_due(old, new_root(tmp_path))


def test_old_folders_are_found_where_the_system_puts_them(tmp_path: Path) -> None:
    an_old_install(tmp_path)

    old = find_old_data("linux", ENV, tmp_path)

    assert old.data_dir == old_root(tmp_path)
    assert old.config_dir == old_config(tmp_path)
    assert old.found


def test_xdg_variables_move_the_old_folders(tmp_path: Path) -> None:
    env = {"XDG_DATA_HOME": str(tmp_path / "d"), "XDG_CONFIG_HOME": str(tmp_path / "c")}
    (tmp_path / "d" / "anima-merger-studio").mkdir(parents=True)

    old = find_old_data("linux", env, tmp_path)

    assert old.data_dir == tmp_path / "d" / "anima-merger-studio"
    assert old.config_dir is None


def test_a_link_in_place_of_an_old_folder_is_not_taken(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    old_root(tmp_path).parent.mkdir(parents=True)
    old_root(tmp_path).symlink_to(target)

    assert find_old_data("linux", ENV, tmp_path).data_dir is None


def test_the_question_is_due_until_the_new_folder_has_settings(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    assert question_due(old, new_root(tmp_path))

    write_json(new_root(tmp_path) / "config" / "settings.json", {})

    assert not question_due(old, new_root(tmp_path))


def test_starting_fresh_is_remembered(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)

    mark_skipped(new_root(tmp_path))

    assert not question_due(old, new_root(tmp_path))


def test_the_size_counts_only_what_is_copied(tmp_path: Path) -> None:
    an_old_install(tmp_path)

    old = find_old_data("linux", ENV, tmp_path)

    assert 0 < old.copy_size < old.total_size


def test_the_copy_brings_data_and_settings_but_not_the_environment(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    root = new_root(tmp_path)

    copy_old_data(old, root)

    assert (root / "library" / "civitai-images" / "7495" / "a.png").read_bytes() == b"png"
    assert (root / "logs" / "setup.log").is_file()
    assert (root / "config" / "window.ini").read_text(encoding="utf-8") == "[w]\n"
    assert (root / "config" / "settings.json").is_file()
    for skipped in ("venv", "sd-scripts", "markers", "work", "cache", "library.json.lock"):
        assert not (root / skipped).exists()
    assert (old_root(tmp_path) / "venv" / "file").is_file()


def test_paths_into_the_old_folder_point_into_the_new_one(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    root = new_root(tmp_path)

    copy_old_data(old, root)

    index = json.loads((root / "library.json").read_text(encoding="utf-8"))
    assert index["loras"][0]["cover"] == str(root / "library" / "civitai-images" / "7495" / "a.png")
    lines = (root / "history.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["entry"]["output"] == str(root / "models" / "m.safetensors")
    assert lines[1] == "not json"
    recent = json.loads((root / "config" / "recent.json").read_text(encoding="utf-8"))
    assert recent["files"] == [str(root / "models" / "m.safetensors")]


def test_a_path_that_only_starts_like_the_old_folder_is_kept(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    near = str(old_root(tmp_path)) + "-backup/x.png"
    write_json(old_root(tmp_path) / "library.json", {"cover": near})
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    index = json.loads((new_root(tmp_path) / "library.json").read_text(encoding="utf-8"))
    assert index["cover"] == near


def test_a_file_without_old_paths_is_copied_byte_for_byte(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    raw = b'{\n "loras": []\n}\n'
    (old_root(tmp_path) / "library.json").write_bytes(raw)
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    assert (new_root(tmp_path) / "library.json").read_bytes() == raw


def test_the_old_default_data_folder_is_no_longer_chosen(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    write_json(old_config(tmp_path) / "settings.json", {"data_dir": str(old_root(tmp_path))})
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    settings = json.loads((new_root(tmp_path) / "config" / "settings.json").read_text("utf-8"))
    assert settings["data_dir"] is None


def test_a_data_folder_chosen_elsewhere_is_kept(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    write_json(old_config(tmp_path) / "settings.json", {"data_dir": "/mnt/big/anima"})
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    settings = json.loads((new_root(tmp_path) / "config" / "settings.json").read_text("utf-8"))
    assert settings["data_dir"] == "/mnt/big/anima"


def test_a_copy_cut_short_is_done_again_over_the_first(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    root = new_root(tmp_path)
    (root / "logs").mkdir(parents=True)
    (root / "logs" / "setup.log").write_text("half", encoding="utf-8")

    copy_old_data(old, root)

    assert (root / "logs" / "setup.log").read_text(encoding="utf-8") == "log"


def test_a_copy_without_room_stops_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    monkeypatch.setattr(old_data, "_free_bytes", lambda folder: 1)

    with pytest.raises(OldDataError, match="room"):
        copy_old_data(old, new_root(tmp_path))

    assert not (new_root(tmp_path) / "library.json").exists()


def test_a_copy_that_fails_says_what_to_do(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)

    def broken(*args: object, **kwargs: object) -> None:
        raise PermissionError("denied")

    monkeypatch.setattr(shutil, "copy2", broken)

    with pytest.raises(OldDataError, match="--move-old-data"):
        copy_old_data(old, new_root(tmp_path))


def test_removing_deletes_both_old_folders(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)

    remove_old_data(old, (new_root(tmp_path),))

    assert not old_root(tmp_path).exists()
    assert not old_config(tmp_path).exists()
    assert not find_old_data("linux", ENV, tmp_path).found


def test_removing_never_touches_the_folder_in_use(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)

    with pytest.raises(OldDataError, match="in use"):
        remove_old_data(old, (old_root(tmp_path),))

    assert old_root(tmp_path).is_dir()


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX, not root")
def test_a_removal_that_fails_says_what_to_do(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    locked = old_root(tmp_path) / "logs"
    locked.chmod(0o500)
    try:
        with pytest.raises(OldDataError, match="by hand"):
            remove_old_data(old, (new_root(tmp_path),))
    finally:
        locked.chmod(0o700)


def test_tool_caches_lists_only_folders_that_exist(tmp_path: Path) -> None:
    (tmp_path / ".cache" / "pip").mkdir(parents=True)
    (tmp_path / ".triton").mkdir()

    found = tool_caches(ENV, tmp_path)

    assert found == (tmp_path / ".cache" / "pip", tmp_path / ".triton")


def test_tool_caches_follow_xdg_cache_home(tmp_path: Path) -> None:
    (tmp_path / "c" / "huggingface").mkdir(parents=True)

    found = tool_caches({"XDG_CACHE_HOME": str(tmp_path / "c")}, tmp_path)

    assert found == (tmp_path / "c" / "huggingface",)


def test_a_json_file_that_cannot_be_read_is_copied_as_it_is(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    (old_root(tmp_path) / "library.json").write_bytes(b"{broken")
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    assert (new_root(tmp_path) / "library.json").read_bytes() == b"{broken"


def test_a_completed_copy_is_marked_even_without_settings(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    (old_config(tmp_path) / "settings.json").unlink()
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    assert was_copied(new_root(tmp_path))
    assert not question_due(old, new_root(tmp_path))


def test_a_copy_leaves_no_partial_file(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    assert list(new_root(tmp_path).rglob("*.partial")) == []


def test_on_macos_one_folder_holds_data_and_settings(tmp_path: Path) -> None:
    folder = tmp_path / "Library" / "Application Support" / "anima-merger-studio"
    folder.mkdir(parents=True)
    write_json(folder / "settings.json", {"data_dir": None})
    (folder / "library.json").write_text("{}", encoding="utf-8")
    old = find_old_data("darwin", ENV, tmp_path)

    assert old.folders == (folder,)
    copy_old_data(old, new_root(tmp_path))
    assert (new_root(tmp_path) / "config" / "settings.json").is_file()
    remove_old_data(old, (new_root(tmp_path),))
    assert not folder.exists()


def test_a_history_line_with_a_line_separator_inside_stays_one_line(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    root = old_root(tmp_path)
    first = json.dumps({"entry": {"note": "a\u2028b"}}, ensure_ascii=False)
    second = json.dumps({"entry": {"output": str(root / "models" / "m.safetensors")}})
    (root / "history.jsonl").write_text(first + "\n" + second + "\n", encoding="utf-8")
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    lines = (new_root(tmp_path) / "history.jsonl").read_text(encoding="utf-8").split("\n")
    assert lines[0] == first
    assert json.loads(lines[1])["entry"]["output"].startswith(str(new_root(tmp_path)))
    assert lines[2] == ""


def test_a_json_file_with_nan_is_copied_as_it_is(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    raw = '{"v": NaN, "p": "' + str(old_root(tmp_path) / "x") + '"}'
    (old_root(tmp_path) / "library.json").write_text(raw, encoding="utf-8")
    old = find_old_data("linux", ENV, tmp_path)

    copy_old_data(old, new_root(tmp_path))

    assert (new_root(tmp_path) / "library.json").read_text(encoding="utf-8") == raw


def test_paths_through_a_linked_home_are_moved_too(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    linked = tmp_path / "linked"
    linked.symlink_to(real)
    an_old_install(linked)
    resolved = str(old_root(real) / "models" / "m.safetensors")
    write_json(old_root(linked) / "library.json", {"a": resolved})
    old = find_old_data("linux", ENV, linked)

    copy_old_data(old, new_root(tmp_path))

    index = json.loads((new_root(tmp_path) / "library.json").read_text(encoding="utf-8"))
    assert index["a"] == str(new_root(tmp_path) / "models" / "m.safetensors")


def test_links_into_the_old_folders_are_found(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    (old_root(tmp_path) / "logs" / "last.log").symlink_to(old_root(tmp_path) / "logs" / "setup.log")
    old = find_old_data("linux", ENV, tmp_path)
    copy_old_data(old, new_root(tmp_path))

    found = links_into(old, new_root(tmp_path))

    assert found == (new_root(tmp_path) / "logs" / "last.log",)


def test_what_is_neither_copied_nor_installed_again_is_named(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    (old_root(tmp_path) / "my notes.txt").write_text("mine", encoding="utf-8")

    old = find_old_data("linux", ENV, tmp_path)

    assert old.not_copied() == (old_root(tmp_path) / "my notes.txt",)


def test_removing_never_touches_a_folder_that_holds_the_app(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    app = old_root(tmp_path) / "app"

    with pytest.raises(OldDataError, match="nothing was removed"):
        remove_old_data(old, (new_root(tmp_path), app))

    assert old_config(tmp_path).is_dir()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="needs Unix permissions, not as root"
)
def test_an_old_folder_that_cannot_be_read_is_a_clear_error(tmp_path: Path) -> None:
    an_old_install(tmp_path)
    old = find_old_data("linux", ENV, tmp_path)
    old_config(tmp_path).chmod(0o000)
    try:
        with pytest.raises(OldDataError, match="cannot be read"):
            old.not_copied()
    finally:
        old_config(tmp_path).chmod(0o755)


def test_an_entry_that_cannot_be_measured_counts_as_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    item = tmp_path / "library.json"
    item.write_text("{}", encoding="utf-8")

    def refused(self: Path) -> os.stat_result:
        raise PermissionError(13, "Permission denied", str(self))

    monkeypatch.setattr(Path, "lstat", refused)

    assert old_data.folder_size(item) == 0
