"""Editing the settings from the settings page: text in, a valid `Settings` or a plain error."""

import errno
import hashlib
from pathlib import Path

import pytest

from anima_merger.runtime import settings_edit
from anima_merger.runtime.data_dir import DataDirError, check_data_dir
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import ModelState
from anima_merger.runtime.settings import (
    SETTINGS_VERSION,
    LinkedModel,
    Settings,
    SettingsError,
    load_settings,
    save_settings,
)
from anima_merger.runtime.settings_edit import (
    describe_data_dir,
    edit_settings,
    linked_model_rows,
    save_edits,
    settings_warnings,
)


def edit(base: Settings | None = None, **changes: object) -> Settings:
    values: dict[str, object] = {
        "data_dir": "",
        "images_dir": "",
        "gpu_index": None,
        "explanation_language": None,
    }
    return edit_settings(base or Settings(), **{**values, **changes})  # type: ignore[arg-type]


def test_the_language_field_is_optional_so_old_files_stay_valid(tmp_path: Path) -> None:
    old = tmp_path / "settings.json"
    old.write_text('{"version": 1, "gpu_index": 1}\n', encoding="utf-8")

    settings = load_settings(old)

    assert settings.explanation_language is None
    assert settings.gpu_index == 1
    assert settings.version == SETTINGS_VERSION


def test_the_language_is_saved_and_read_back(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"

    save_settings(target, Settings(explanation_language="it"))

    assert load_settings(target).explanation_language == "it"


def test_an_unknown_language_in_the_file_is_refused(tmp_path: Path) -> None:
    from anima_merger.runtime.settings import InvalidSettings

    target = tmp_path / "settings.json"
    target.write_text('{"version": 1, "explanation_language": "fr"}', encoding="utf-8")

    with pytest.raises(InvalidSettings, match="explanation_language"):
        load_settings(target)


def test_blank_fields_choose_nothing() -> None:
    assert edit() == Settings()


def test_every_field_is_set_from_text(tmp_path: Path) -> None:
    result = edit(
        data_dir=f"  {tmp_path / 'data'}  ",
        images_dir=str(tmp_path / "images"),
        gpu_index=2,
        explanation_language="en",
    )

    assert result.data_dir == tmp_path / "data"
    assert result.images_dir == tmp_path / "images"
    assert result.gpu_index == 2
    assert result.explanation_language == "en"


def test_the_links_and_the_version_are_kept(tmp_path: Path) -> None:
    link = LinkedModel(
        key="vae", path=tmp_path / "v.safetensors", size=1, sha256="a" * 64, mtime_ns=1
    )
    base = Settings(linked_models=(link,), gpu_index=1)

    result = edit(base, gpu_index=None)

    assert result.linked_models == (link,)
    assert result.gpu_index is None
    assert result.version == SETTINGS_VERSION


def test_a_relative_data_folder_is_explained_in_words() -> None:
    with pytest.raises(SettingsError) as caught:
        edit(data_dir="models/data")

    text = str(caught.value)
    assert text.startswith("Data folder")
    assert "full path" in text
    assert "ValidationError" not in text and "pydantic" not in text


def test_a_relative_images_folder_names_the_images_folder() -> None:
    with pytest.raises(SettingsError, match="Images folder"):
        edit(images_dir="pics")


@pytest.mark.parametrize("gpu", [-1, 64, 1000])
def test_a_gpu_out_of_range_is_explained(gpu: int) -> None:
    with pytest.raises(SettingsError, match=r"Graphics card.*0 and 63"):
        edit(gpu_index=gpu)


def test_an_unknown_language_is_explained() -> None:
    with pytest.raises(SettingsError, match="Language: "):
        edit(explanation_language="fr")


def test_the_root_of_a_disk_cannot_be_the_data_folder() -> None:
    with pytest.raises(DataDirError, match="root of a disk"):
        edit(data_dir="/")


def test_a_data_folder_that_is_a_file_is_refused(tmp_path: Path) -> None:
    a_file = tmp_path / "file"
    a_file.write_text("x", encoding="utf-8")

    with pytest.raises(DataDirError, match="not a folder"):
        edit(data_dir=str(a_file))


def test_an_images_folder_that_is_a_file_is_refused(tmp_path: Path) -> None:
    a_file = tmp_path / "file"
    a_file.write_text("x", encoding="utf-8")

    with pytest.raises(SettingsError, match="not a folder"):
        edit(images_dir=str(a_file))


def test_an_images_folder_that_does_not_exist_yet_is_fine(tmp_path: Path) -> None:
    assert edit(images_dir=str(tmp_path / "new")).images_dir == tmp_path / "new"


def small_model(key: str, content: bytes) -> CatalogModel:
    return CatalogModel(
        key, key.title(), f"{key}.safetensors", len(content), hashlib.sha256(content).hexdigest()
    )


def test_a_model_that_is_not_linked_is_missing() -> None:
    model = small_model("vae", b"abc")

    (row,) = linked_model_rows(Settings(), catalog=(model,))

    assert row.state is ModelState.MISSING
    assert row.label == "Vae"
    assert row.path is None
    assert "not linked" in row.advice.lower()


def test_a_linked_file_that_did_not_change_is_ready(tmp_path: Path) -> None:
    content = b"abc"
    model = small_model("vae", content)
    path = tmp_path / "vae.safetensors"
    path.write_bytes(content)
    link = LinkedModel(
        key="vae",
        path=path,
        size=len(content),
        sha256=model.sha256,
        mtime_ns=path.stat().st_mtime_ns,
    )

    (row,) = linked_model_rows(Settings(linked_models=(link,)), catalog=(model,))

    assert row.state is ModelState.READY
    assert row.path == path
    assert row.advice == ""


def test_a_linked_file_that_changed_must_be_checked_again(tmp_path: Path) -> None:
    model = small_model("vae", b"abc")
    path = tmp_path / "vae.safetensors"
    path.write_bytes(b"abd")
    link = LinkedModel(key="vae", path=path, size=3, sha256=model.sha256, mtime_ns=1)

    (row,) = linked_model_rows(Settings(linked_models=(link,)), catalog=(model,))

    assert row.state is ModelState.RECHECK
    assert "Verify" in row.advice and "Runtime and models" in row.advice


def test_a_linked_file_that_is_gone_is_said_so(tmp_path: Path) -> None:
    model = small_model("vae", b"abc")
    link = LinkedModel(
        key="vae", path=tmp_path / "gone.safetensors", size=3, sha256=model.sha256, mtime_ns=1
    )

    (row,) = linked_model_rows(Settings(linked_models=(link,)), catalog=(model,))

    assert row.state is ModelState.FILE_GONE
    assert "no longer" in row.advice


def test_the_default_catalog_lists_the_text_encoder_and_the_vae() -> None:
    keys = [row.key for row in linked_model_rows(Settings())]

    assert keys == ["text_encoder", "vae"]


def test_the_data_folder_in_use_is_the_default_without_a_choice(tmp_path: Path) -> None:
    text = describe_data_dir(Settings(), "linux", {}, tmp_path)

    assert str(tmp_path / ".local" / "share" / "anima-merger-studio") in text
    assert "default" in text


def test_the_data_folder_in_use_is_the_saved_one(tmp_path: Path) -> None:
    text = describe_data_dir(Settings(data_dir=tmp_path / "mine"), "linux", {}, tmp_path)

    assert str(tmp_path / "mine") in text
    assert "settings" in text


def test_the_variable_wins_over_the_saved_folder_and_the_text_says_so(tmp_path: Path) -> None:
    environment = {"ANIMA_MERGER_DATA_DIR": str(tmp_path / "var")}

    text = describe_data_dir(Settings(data_dir=tmp_path / "mine"), "linux", environment, tmp_path)

    assert str(tmp_path / "var") in text
    assert "ANIMA_MERGER_DATA_DIR" in text
    assert "wins" in text


def test_a_bad_variable_is_explained_instead_of_raised(tmp_path: Path) -> None:
    text = describe_data_dir(Settings(), "linux", {"ANIMA_MERGER_DATA_DIR": "relative"}, tmp_path)

    assert "full path" in text


FIELDS: dict[str, object] = {
    "data_dir": "",
    "images_dir": "",
    "gpu_index": None,
    "explanation_language": None,
}


def save(path: Path, **changes: object) -> settings_edit.SavedEdits:
    return save_edits(path, **{**FIELDS, **changes})  # type: ignore[arg-type]


def link_to(tmp_path: Path, key: str = "vae") -> LinkedModel:
    return LinkedModel(
        key=key, path=tmp_path / f"{key}.safetensors", size=1, sha256="a" * 64, mtime_ns=1
    )


def test_the_edits_are_applied_to_the_file_as_it_is_now_not_as_it_was_shown(
    tmp_path: Path,
) -> None:
    target = tmp_path / "conf" / "settings.json"
    save_settings(target, Settings(gpu_index=1))
    # `models link` runs while the page is open
    save_settings(target, Settings(gpu_index=1, linked_models=(link_to(tmp_path),)))

    result = save(target, gpu_index=3)

    on_disk = load_settings(target)
    assert on_disk.linked_models == (link_to(tmp_path),)
    assert on_disk.gpu_index == 3
    assert result.settings == on_disk


def test_a_settings_file_that_cannot_be_read_is_an_error_and_is_not_replaced(
    tmp_path: Path,
) -> None:
    target = tmp_path / "settings.json"
    target.write_text("not json", encoding="utf-8")

    with pytest.raises(SettingsError, match="not valid JSON"):
        save(target, gpu_index=1)

    assert target.read_text(encoding="utf-8") == "not json"


def test_nothing_is_saved_when_a_value_is_wrong(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"

    with pytest.raises(SettingsError, match="Graphics card"):
        save(target, gpu_index=99)

    assert not target.exists()


def test_a_new_data_folder_is_saved_with_the_warnings_of_the_access_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "conf" / "settings.json"
    monkeypatch.setattr(settings_edit, "check_data_dir_access", lambda paths: ("be careful",))

    result = save(target, data_dir=str(tmp_path / "data"))

    assert result.data_dir_changed
    assert result.warnings == ("be careful",)
    assert load_settings(target).data_dir == tmp_path / "data"


def test_a_data_folder_that_the_access_check_refuses_is_not_saved(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    folder = tmp_path / "data"
    folder.mkdir()
    folder.chmod(0o777)
    try:
        with pytest.raises(DataDirError, match="chmod"):
            save(target, data_dir=str(folder))
    finally:
        folder.chmod(0o700)

    assert not target.exists()


def test_the_data_folder_checks_run_in_the_order_of_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[str] = []

    def first(folder: Path) -> Path:
        calls.append("dir")
        return check_data_dir(folder)

    def second(paths: object) -> tuple[str, ...]:
        calls.append("access")
        return ()

    monkeypatch.setattr(settings_edit, "check_data_dir", first)
    monkeypatch.setattr(settings_edit, "check_data_dir_access", second)

    save(tmp_path / "settings.json", data_dir=str(tmp_path / "data"))

    assert calls == ["dir", "access"]


def test_an_unchanged_data_folder_is_not_checked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "settings.json"
    save_settings(target, Settings(data_dir=tmp_path / "data"))

    def never(*_args: object) -> object:
        raise AssertionError("the folder did not change")

    monkeypatch.setattr(settings_edit, "check_data_dir", never)
    monkeypatch.setattr(settings_edit, "check_data_dir_access", never)

    result = save(target, data_dir=str(tmp_path / "data"), gpu_index=2)

    assert not result.data_dir_changed
    assert result.warnings == ()
    assert load_settings(target).gpu_index == 2


def test_clearing_the_data_folder_needs_no_check(tmp_path: Path) -> None:
    target = tmp_path / "settings.json"
    save_settings(target, Settings(data_dir=tmp_path / "data"))

    result = save(target, data_dir="")

    assert result.data_dir_changed
    assert load_settings(target).data_dir is None


def test_a_data_folder_that_is_a_link_is_accepted_like_setup_does(tmp_path: Path) -> None:
    # Same rule as `setup --data-dir`: the folder may be a link (to keep it on another disk);
    # only the parts inside it that the app runs must not be links (data_dir_access).
    real = tmp_path / "real"
    real.mkdir(mode=0o700)
    link = tmp_path / "link"
    link.symlink_to(real)
    target = tmp_path / "settings.json"

    save(target, data_dir=str(link))

    assert load_settings(target).data_dir == link


def test_the_settings_folder_cannot_be_the_data_folder(tmp_path: Path) -> None:
    target = tmp_path / "conf" / "settings.json"
    target.parent.mkdir()

    with pytest.raises(DataDirError, match="settings"):
        save(target, data_dir=str(target.parent))
    assert not target.exists()


def test_a_folder_inside_the_settings_folder_is_fine(tmp_path: Path) -> None:
    target = tmp_path / "conf" / "settings.json"
    target.parent.mkdir()

    save(target, data_dir=str(target.parent / "data"))

    assert load_settings(target).data_dir == target.parent / "data"


def test_the_settings_warnings_include_a_config_folder_others_may_write(tmp_path: Path) -> None:
    folder = tmp_path / "conf"
    folder.mkdir()
    folder.chmod(0o777)
    try:
        warnings = settings_warnings(folder / "settings.json")
    finally:
        folder.chmod(0o700)

    assert len(warnings) == 1 and "other users" in warnings[0]


def test_there_are_no_settings_warnings_for_a_private_folder(tmp_path: Path) -> None:
    assert settings_warnings(tmp_path / "settings.json") == ()


def test_a_new_images_folder_that_cannot_be_made_is_refused_and_an_old_one_is_kept(
    tmp_path: Path,
) -> None:
    (tmp_path / "file").write_bytes(b"x")
    folder = tmp_path / "file" / "pics"
    choices = {"data_dir": "", "gpu_index": None, "explanation_language": None}

    with pytest.raises(SettingsError, match="cannot be made"):
        edit_settings(Settings(), images_dir=str(folder), **choices)  # type: ignore[arg-type]

    kept = edit_settings(
        Settings(images_dir=folder),  # a disk that is not connected now, for example
        images_dir=str(folder),
        **choices,  # type: ignore[arg-type]
    )
    assert kept.images_dir == folder


def test_an_images_folder_that_cannot_be_written_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings_edit, "unusable_reason", lambda _folder: errno.EACCES)

    with pytest.raises(SettingsError, match="cannot be saved in this folder"):
        edit(images_dir=str(tmp_path))
