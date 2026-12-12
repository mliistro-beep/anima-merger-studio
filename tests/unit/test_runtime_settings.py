"""The settings file: read back as untrusted input, written safely, never overwritten if broken."""

import json
import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from anima_merger.runtime.data_dir import MAX_SETTINGS_BYTES
from anima_merger.runtime.settings import (
    MAX_LINKED_MODELS,
    SETTINGS_VERSION,
    InvalidSettings,
    LinkedModel,
    Settings,
    SettingsError,
    UnsupportedSettingsVersion,
    load_settings,
    save_settings,
    with_data_dir,
    with_linked_model,
    without_linked_model,
)

SHA = "ab" * 32


def linked(key: str = "vae", path: str = "/models/vae.safetensors") -> LinkedModel:
    return LinkedModel(key=key, path=Path(path), size=10, sha256=SHA, mtime_ns=5)


def full_settings() -> Settings:
    return Settings(
        data_dir=Path("/big/disk/data"),
        linked_models=(linked(), linked("text_encoder", "/models/qwen.safetensors")),
        gpu_index=1,
        images_dir=Path("/pictures/anima"),
    )


def write(path: Path, data: Any) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    return path


def valid_data(**changes: Any) -> dict[str, Any]:
    return {"version": SETTINGS_VERSION, **changes}


def test_the_defaults_choose_nothing() -> None:
    settings = Settings()
    assert settings.version == SETTINGS_VERSION == 1
    assert settings.data_dir is None
    assert settings.linked_models == ()
    assert settings.gpu_index is None
    assert settings.images_dir is None


def test_a_missing_file_gives_the_defaults(tmp_path: Path) -> None:
    assert load_settings(tmp_path / "settings.json") == Settings()


def test_saved_settings_are_read_back_equal(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"

    save_settings(target, full_settings())

    assert load_settings(target) == full_settings()


def test_the_file_is_readable_json_with_a_version(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    save_settings(target, full_settings())
    text = target.read_text(encoding="utf-8")
    data = json.loads(text)
    assert data["version"] == 1
    assert data["data_dir"] == "/big/disk/data"
    assert data["linked_models"][0] == {
        "key": "vae",
        "path": "/models/vae.safetensors",
        "size": 10,
        "sha256": SHA,
        "mtime_ns": 5,
    }
    assert text.endswith("}\n")
    assert "\n  " in text  # indented: the user may read or fix it by hand


def test_saving_creates_the_config_folder_and_leaves_no_partial(tmp_path: Path) -> None:
    target = tmp_path / "conf" / "anima-merger-studio" / "settings.json"

    save_settings(target, Settings(gpu_index=0))

    assert [p.name for p in target.parent.iterdir()] == ["settings.json"]


def test_saving_again_replaces_the_valid_file(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    save_settings(target, Settings(gpu_index=0))

    save_settings(target, Settings(gpu_index=2))

    assert load_settings(target).gpu_index == 2


def test_the_settings_cannot_be_changed_in_place() -> None:
    settings = Settings()
    with pytest.raises(ValidationError):
        settings.gpu_index = 3  # type: ignore[misc]
    assert settings.model_copy(update={"gpu_index": 3}).gpu_index == 3


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("{not json", "not valid JSON"),
        ("[1, 2]", "must be a JSON object"),
        ("", "not valid JSON"),
    ],
)
def test_a_damaged_file_is_an_error_that_says_what_to_do(
    tmp_path: Path, text: str, said: str
) -> None:
    target = write(tmp_path / "settings.json", text)

    with pytest.raises(InvalidSettings) as caught:
        load_settings(target)

    message = str(caught.value)
    assert repr(str(target)) in message
    assert said in message
    assert "rename" in message


def test_a_json_mistake_is_located_for_a_fix_by_hand(tmp_path: Path) -> None:
    target = write(tmp_path / "settings.json", '{"version": 1,\n "gpu_index": }')
    with pytest.raises(InvalidSettings, match="line 2, column 15"):
        load_settings(target)


def test_saved_paths_are_normalized(tmp_path: Path) -> None:
    data = valid_data(data_dir="/a/./b/../c/", images_dir="/p//q")
    settings = load_settings(write(tmp_path / "settings.json", data))
    assert settings.data_dir == Path("/a/c")
    assert settings.images_dir == Path("/p/q")


def test_a_special_file_in_place_of_the_settings_does_not_block(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    os.mkfifo(target)
    with pytest.raises(SettingsError, match="not a regular file"):
        load_settings(target)


def test_a_file_that_is_not_utf8_is_an_error(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_bytes(b'{"version": 1, "x": "\xff"}')
    with pytest.raises(InvalidSettings, match="not valid UTF-8"):
        load_settings(target)


def test_a_file_that_is_too_big_is_not_read(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.write_bytes(b" " * (MAX_SETTINGS_BYTES + 1))
    with pytest.raises(InvalidSettings, match="too big"):
        load_settings(target)


def test_a_folder_in_place_of_the_file_is_an_error(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    target.mkdir()
    with pytest.raises(SettingsError, match="could not be read"):
        load_settings(target)


def test_a_file_from_a_newer_app_is_told_apart(tmp_path: Path) -> None:
    target = write(tmp_path / "settings.json", valid_data(version=2))
    with pytest.raises(UnsupportedSettingsVersion) as caught:
        load_settings(target)
    assert "newer version" in str(caught.value)
    assert "Update the app" in str(caught.value)


@pytest.mark.parametrize(
    ("changes", "place"),
    [
        ({"version": 0}, "version"),
        ({"version": True}, "version"),
        ({"data_dir": "relative/data"}, "data_dir"),
        ({"data_dir": 7}, "data_dir"),
        ({"data_dir": "/data/\x00x"}, "data_dir"),
        ({"data_dir": "/" + "x" * 5000}, "data_dir"),
        ({"images_dir": "pictures"}, "images_dir"),
        ({"gpu_index": -1}, "gpu_index"),
        ({"gpu_index": 64}, "gpu_index"),
        ({"gpu_index": "0"}, "gpu_index"),
        ({"gpu_index": True}, "gpu_index"),
        ({"unknown_field": 1}, "unknown_field"),
        ({"linked_models": {"vae": {}}}, "linked_models"),
    ],
)
def test_a_wrong_value_is_refused_and_named(
    tmp_path: Path, changes: dict[str, Any], place: str
) -> None:
    target = write(tmp_path / "settings.json", valid_data(**changes))

    with pytest.raises(InvalidSettings) as caught:
        load_settings(target)

    assert place in str(caught.value)
    assert "\x00" not in str(caught.value)


def test_a_missing_version_is_refused(tmp_path: Path) -> None:
    target = write(tmp_path / "settings.json", {"gpu_index": 0})
    with pytest.raises(InvalidSettings, match="version"):
        load_settings(target)


def model_data(**changes: Any) -> dict[str, Any]:
    base = {"key": "vae", "path": "/m/vae.safetensors", "size": 1, "sha256": SHA, "mtime_ns": 2}
    return {**base, **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"key": ""},
        {"key": "Has Spaces"},
        {"key": "../up"},
        {"key": "k" * 65},
        {"path": "vae.safetensors"},
        {"path": "/m/vae.ckpt"},
        {"size": -1},
        {"size": 1.5},
        {"sha256": "AB" * 32},
        {"sha256": "ab"},
        {"mtime_ns": -1},
        {"extra": 1},
    ],
)
def test_a_wrong_linked_model_is_refused(tmp_path: Path, changes: dict[str, Any]) -> None:
    data = valid_data(linked_models=[model_data(**changes)])
    target = write(tmp_path / "settings.json", data)
    with pytest.raises(InvalidSettings, match="linked_models"):
        load_settings(target)


def test_two_links_for_the_same_model_are_refused(tmp_path: Path) -> None:
    data = valid_data(linked_models=[model_data(), model_data(path="/other/vae.safetensors")])
    target = write(tmp_path / "settings.json", data)
    with pytest.raises(InvalidSettings, match="more than once"):
        load_settings(target)


def test_too_many_links_are_refused(tmp_path: Path) -> None:
    models = [model_data(key=f"m{i}") for i in range(MAX_LINKED_MODELS + 1)]
    target = write(tmp_path / "settings.json", valid_data(linked_models=models))
    with pytest.raises(InvalidSettings, match="linked_models"):
        load_settings(target)


def test_the_link_of_a_model_is_found_by_key() -> None:
    settings = full_settings()
    assert settings.linked_model("vae") == linked()
    assert settings.linked_model("dit") is None


def test_another_data_folder_gives_new_validated_settings() -> None:
    settings = full_settings()
    changed = with_data_dir(settings, Path("/other/./disk/data"))
    assert changed.data_dir == Path("/other/disk/data")
    assert changed.linked_models == settings.linked_models
    assert settings.data_dir == Path("/big/disk/data")


@pytest.mark.parametrize("bad", ["relative/data", "/data/\x1b[31m"])
def test_a_data_folder_that_cannot_be_used_is_an_error(bad: str) -> None:
    with pytest.raises(SettingsError) as caught:
        with_data_dir(Settings(), Path(bad))
    assert "cannot be the data folder" in str(caught.value)
    assert "\x1b[31m" not in str(caught.value).replace("\\x1b", "")


def test_a_broken_file_is_never_overwritten(tmp_path: Path) -> None:
    target = write(tmp_path / "settings.json", "{broken")

    with pytest.raises(InvalidSettings):
        save_settings(target, Settings(gpu_index=1))

    assert target.read_text(encoding="utf-8") == "{broken"
    assert [p.name for p in tmp_path.iterdir()] == ["settings.json"]


def test_a_file_from_a_newer_app_is_never_overwritten(tmp_path: Path) -> None:
    target = write(tmp_path / "settings.json", valid_data(version=9))
    before = target.read_text(encoding="utf-8")

    with pytest.raises(UnsupportedSettingsVersion):
        save_settings(target, Settings())

    assert target.read_text(encoding="utf-8") == before


def test_a_link_in_place_of_the_file_is_not_written_through(tmp_path: Path) -> None:
    real = write(tmp_path / "real.json", valid_data())
    target = tmp_path / "settings.json"
    target.symlink_to(real)

    with pytest.raises(SettingsError) as caught:
        save_settings(target, Settings(gpu_index=1))

    assert "is a link" in str(caught.value)
    assert "Replace the link with a real file" in str(caught.value)

    assert json.loads(real.read_text(encoding="utf-8")) == valid_data()


def test_a_config_folder_that_cannot_be_made_is_an_error(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    try:
        with pytest.raises(SettingsError, match="could not be created"):
            save_settings(locked / "conf" / "settings.json", Settings())
    finally:
        locked.chmod(0o700)


def test_a_file_in_place_of_the_config_folder_is_an_error(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(SettingsError, match="could not be read"):
        save_settings(blocker / "settings.json", Settings())


def test_a_new_link_is_added_after_the_others() -> None:
    settings = Settings(linked_models=(linked(),))
    new = linked("text_encoder", "/models/qwen.safetensors")

    changed = with_linked_model(settings, new)

    assert changed.linked_models == (linked(), new)
    assert settings.linked_models == (linked(),)


def test_a_link_for_the_same_model_replaces_the_old_one_in_place() -> None:
    settings = full_settings()
    new = linked("vae", "/elsewhere/vae.safetensors")

    changed = with_linked_model(settings, new)

    assert changed.linked_models == (new, settings.linked_models[1])
    assert changed.data_dir == settings.data_dir
    assert changed.gpu_index == 1


def test_one_link_too_many_is_an_error_that_says_what_to_do() -> None:
    links = tuple(linked(f"m{index}") for index in range(MAX_LINKED_MODELS))
    with pytest.raises(SettingsError, match="unlink"):
        with_linked_model(Settings(linked_models=links), linked("one-more"))


def test_a_link_is_removed_by_its_key_and_the_rest_is_kept() -> None:
    settings = full_settings()

    changed = without_linked_model(settings, "vae")

    assert [model.key for model in changed.linked_models] == ["text_encoder"]
    assert changed.images_dir == settings.images_dir
    assert without_linked_model(settings, "unknown") == settings


def test_the_settings_file_is_private_to_the_user(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    old = os.umask(0o000)
    try:
        save_settings(target, Settings(gpu_index=0))
        save_settings(target, Settings(gpu_index=1))  # the replacement stays private too
    finally:
        os.umask(old)

    assert target.stat().st_mode & 0o777 == 0o600
