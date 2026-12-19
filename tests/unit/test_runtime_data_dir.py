"""Where the data folder and the settings file live, per operating system, without Qt."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from anima_merger.runtime.data_dir import (
    APP_DIR_NAME,
    APP_HOME_ENV,
    DATA_DIR_ENV,
    MAX_SETTINGS_BYTES,
    SETTINGS_FILE_NAME,
    DataDirError,
    app_home,
    check_app_home_writable,
    check_data_dir,
    chosen_data_dir,
    default_config_dir,
    default_data_dir,
    saved_data_dir,
    settings_file,
    system_data_dir,
    window_state_file,
)

HOME = Path("/home/someone")


def test_the_folder_name_is_the_app_name() -> None:
    assert APP_DIR_NAME == "anima-merger-studio"
    assert DATA_DIR_ENV == "ANIMA_MERGER_DATA_DIR"


def test_linux_defaults_follow_the_xdg_layout() -> None:
    assert default_data_dir("linux", {}, HOME) == HOME / ".local/share/anima-merger-studio"
    assert default_config_dir("linux", {}, HOME) == HOME / ".config/anima-merger-studio"


def test_linux_honours_the_xdg_variables() -> None:
    env = {"XDG_DATA_HOME": "/data/x", "XDG_CONFIG_HOME": "/conf/y"}
    assert default_data_dir("linux", env, HOME) == Path("/data/x/anima-merger-studio")
    assert default_config_dir("linux", env, HOME) == Path("/conf/y/anima-merger-studio")


@pytest.mark.parametrize("value", ["", "relative/folder", "  "])
def test_an_empty_or_relative_xdg_variable_is_ignored(value: str) -> None:
    env = {"XDG_DATA_HOME": value, "XDG_CONFIG_HOME": value}
    assert default_data_dir("linux", env, HOME) == HOME / ".local/share/anima-merger-studio"
    assert default_config_dir("linux", env, HOME) == HOME / ".config/anima-merger-studio"


def test_macos_uses_application_support_for_both() -> None:
    expected = HOME / "Library/Application Support/anima-merger-studio"
    assert default_data_dir("darwin", {}, HOME) == expected
    assert default_config_dir("darwin", {"XDG_DATA_HOME": "/data/x"}, HOME) == expected


def test_windows_uses_local_and_roaming_app_data() -> None:
    assert default_data_dir("win32", {}, HOME) == HOME / "AppData/Local/anima-merger-studio"
    assert default_config_dir("win32", {}, HOME) == HOME / "AppData/Roaming/anima-merger-studio"


def test_the_settings_file_is_in_the_config_folder() -> None:
    assert SETTINGS_FILE_NAME == "settings.json"
    expected = HOME / ".config/anima-merger-studio/settings.json"
    assert settings_file("linux", {}, HOME) == expected


def test_the_window_state_file_is_next_to_the_settings_file() -> None:
    expected = HOME / ".config/anima-merger-studio/window.ini"
    assert window_state_file("linux", {}, HOME) == expected
    custom = {"XDG_CONFIG_HOME": "/cfg"}
    assert window_state_file("linux", custom, HOME) == Path("/cfg/anima-merger-studio/window.ini")
    assert (
        window_state_file("linux", custom, HOME).parent
        == settings_file("linux", custom, HOME).parent
    )


def test_without_a_choice_the_default_data_folder_is_used() -> None:
    default = Path("/default/data")
    assert chosen_data_dir({}, None, default) == default
    assert chosen_data_dir({DATA_DIR_ENV: ""}, None, default) == default


def test_the_saved_folder_wins_over_the_default() -> None:
    assert chosen_data_dir({}, Path("/saved/data"), Path("/default")) == Path("/saved/data")


def test_the_environment_variable_wins_over_the_saved_folder() -> None:
    env = {DATA_DIR_ENV: "/from/env"}
    assert chosen_data_dir(env, Path("/saved/data"), Path("/default")) == Path("/from/env")


def test_the_chosen_folder_is_normalized() -> None:
    env = {DATA_DIR_ENV: "/from/./env/../here/"}
    assert chosen_data_dir(env, None, Path("/default")) == Path("/from/here")


def test_a_relative_folder_in_the_variable_is_an_error_that_says_what_to_do() -> None:
    with pytest.raises(DataDirError) as caught:
        chosen_data_dir({DATA_DIR_ENV: "my/data"}, None, Path("/default"))
    text = str(caught.value)
    assert DATA_DIR_ENV in text
    assert "'my/data'" in text
    assert "full path" in text


def test_a_variable_with_control_characters_is_refused_and_escaped() -> None:
    with pytest.raises(DataDirError) as caught:
        chosen_data_dir({DATA_DIR_ENV: "/data/\x1b[31mred"}, None, Path("/default"))
    assert "\x1b" not in str(caught.value)


def test_a_folder_that_exists_or_can_be_created_is_accepted(tmp_path: Path) -> None:
    assert check_data_dir(tmp_path) == tmp_path
    assert check_data_dir(tmp_path / "new" / "deeper") == tmp_path / "new" / "deeper"
    assert not (tmp_path / "new").exists()


def test_a_file_in_the_way_is_an_error_that_names_it(tmp_path: Path) -> None:
    blocker = tmp_path / "file.txt"
    blocker.write_text("x")
    with pytest.raises(DataDirError) as caught:
        check_data_dir(blocker / "data")
    text = str(caught.value)
    assert repr(str(blocker)) in text
    assert "not a folder" in text
    assert DATA_DIR_ENV in text


def test_a_dangling_link_in_the_way_is_an_error(tmp_path: Path) -> None:
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "nowhere")
    with pytest.raises(DataDirError, match="not a folder"):
        check_data_dir(link / "data")


def test_the_root_of_the_disk_cannot_be_the_data_folder() -> None:
    with pytest.raises(DataDirError, match="root"):
        check_data_dir(Path("/"))


def test_a_folder_that_cannot_be_looked_at_is_a_typed_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(path: object) -> bool:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr("os.path.lexists", refuse)
    with pytest.raises(DataDirError, match=r"could not be checked \(PermissionError\)"):
        check_data_dir(Path("/locked/data"))


def write_settings(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    return path


def test_the_saved_folder_is_read_without_the_settings_model(tmp_path: Path) -> None:
    path = write_settings(tmp_path, '{"version": 1, "data_dir": "/big/./disk/data/", "x": [1]}')
    assert saved_data_dir(path) == Path("/big/disk/data")


def test_no_file_or_no_saved_folder_gives_none(tmp_path: Path) -> None:
    assert saved_data_dir(tmp_path / "settings.json") is None
    assert saved_data_dir(write_settings(tmp_path, '{"version": 1}')) is None
    assert saved_data_dir(write_settings(tmp_path, '{"data_dir": null}')) is None
    assert saved_data_dir(write_settings(tmp_path, "[1, 2]")) is None


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("{broken", "not valid JSON"),
        ('{"data_dir": 7}', "must be text"),
        ('{"data_dir": "relative/data"}', "is not a full path"),
        ('{"data_dir": "/' + "x" * 5000 + '"}', "is longer than 4096 characters"),
        ('{"data_dir": "/data/\\u001b[31m"}', "control or invisible characters"),
        (" " * (MAX_SETTINGS_BYTES + 1), "too big"),
    ],
)
def test_a_saved_folder_that_cannot_be_used_is_an_error(
    tmp_path: Path, text: str, said: str
) -> None:
    path = write_settings(tmp_path, text)
    with pytest.raises(DataDirError) as caught:
        saved_data_dir(path)
    assert said in str(caught.value)
    assert repr(str(path)) in str(caught.value)
    assert "\x1b" not in str(caught.value)


def test_settings_that_are_not_utf8_or_not_a_file_are_an_error(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_bytes(b'{"data_dir": "\xff"}')
    with pytest.raises(DataDirError, match="not valid JSON"):
        saved_data_dir(path)
    path.unlink()
    path.mkdir()
    with pytest.raises(DataDirError, match="could not be read"):
        saved_data_dir(path)


def test_the_location_modules_need_only_the_standard_library() -> None:
    # launcher.py runs with the system Python, before the venv exists.
    code = (
        "import sys; import anima_merger.runtime.data_dir, anima_merger.runtime.paths; "
        "print(sorted(m for m in ('pydantic', 'torch', 'numpy', 'PySide6') if m in sys.modules))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"


# --- r9a: everything in the folder of the app (ANIMA_MERGER_HOME, set by launcher.py) ---

APP = Path("/opt/someone/anima-merger-studio")


def test_the_launcher_variable_puts_data_and_settings_in_the_app_folder() -> None:
    env = {APP_HOME_ENV: str(APP), "XDG_DATA_HOME": "/data/x", "XDG_CONFIG_HOME": "/conf/y"}

    assert APP_HOME_ENV == "ANIMA_MERGER_HOME"
    for platform in ("linux", "darwin", "win32"):
        assert default_data_dir(platform, env, HOME) == APP / "data"
        assert default_config_dir(platform, env, HOME) == APP / "data" / "config"
        assert settings_file(platform, env, HOME) == APP / "data" / "config" / SETTINGS_FILE_NAME


def test_the_app_folder_of_the_variable_is_normalized_and_must_be_a_full_path() -> None:
    assert app_home({APP_HOME_ENV: "/opt/x/../app/"}) == Path("/opt/app")
    assert app_home({}) is None
    assert app_home({APP_HOME_ENV: ""}) is None
    with pytest.raises(DataDirError, match=APP_HOME_ENV):
        app_home({APP_HOME_ENV: "relative/app"})
    with pytest.raises(DataDirError, match=APP_HOME_ENV):
        app_home({APP_HOME_ENV: "/opt/app\u200b"})


def test_the_window_state_stays_beside_the_settings_in_the_app_folder() -> None:
    env = {APP_HOME_ENV: str(APP)}
    assert window_state_file("linux", env, HOME) == APP / "data" / "config" / "window.ini"


def test_an_app_folder_longer_than_the_limit_is_refused() -> None:
    with pytest.raises(DataDirError, match=APP_HOME_ENV):
        app_home({APP_HOME_ENV: "/" + "a" * 5000})


def test_the_system_data_folder_ignores_the_app_folder() -> None:
    env = {APP_HOME_ENV: str(APP)}
    assert system_data_dir("linux", env, HOME) == HOME / ".local/share/anima-merger-studio"


def test_an_app_folder_that_can_be_written_is_accepted(tmp_path: Path) -> None:
    check_app_home_writable(tmp_path / "app")  # not there yet: its parent decides
    (tmp_path / "app" / "data").mkdir(parents=True)
    check_app_home_writable(tmp_path / "app")


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0, reason="POSIX permissions, not root"
)
def test_an_app_folder_that_cannot_be_written_stops_with_what_to_do(tmp_path: Path) -> None:
    app = tmp_path / "app"
    app.mkdir()
    app.chmod(0o555)
    try:
        with pytest.raises(DataDirError) as raised:
            check_app_home_writable(app)
    finally:
        app.chmod(0o755)
    text = str(raised.value)
    assert str(app) in text and "Copy the app" in text
