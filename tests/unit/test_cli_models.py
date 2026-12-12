"""The `models` command: the state of the models for the previews, link, unlink, verify."""

import hashlib
import json
import os
from pathlib import Path

import pytest

from anima_merger import cli
from anima_merger.cli import main
from anima_merger.runtime import model_catalog
from anima_merger.runtime.model_catalog import CatalogModel
from anima_merger.runtime.model_check import verify_model_file
from anima_merger.runtime.model_download import ModelDownloadError
from anima_merger.runtime.settings import LinkedModel, SettingsError

ENCODER_BYTES = b"text encoder bytes"
VAE_BYTES = b"vae bytes"
ENCODER = CatalogModel(
    "text_encoder",
    "Text encoder",
    "encoder.safetensors",
    len(ENCODER_BYTES),
    hashlib.sha256(ENCODER_BYTES).hexdigest(),
)
VAE = CatalogModel(
    "vae", "VAE", "vae.safetensors", len(VAE_BYTES), hashlib.sha256(VAE_BYTES).hexdigest()
)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch home with a tiny catalog: neither the real settings nor the real models."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "share"))
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    monkeypatch.setattr(model_catalog, "CATALOG", (ENCODER, VAE))
    return tmp_path


def settings_path(home: Path) -> Path:
    return home / "config" / "anima-merger-studio" / "settings.json"


def saved_links(home: Path) -> dict[str, dict[str, object]]:
    data = json.loads(settings_path(home).read_text(encoding="utf-8"))
    return {link["key"]: link for link in data["linked_models"]}


def put(folder: Path, name: str, content: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(content)
    return path


def test_without_links_every_model_is_missing_and_nothing_is_written(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models"]) == 0

    out = capsys.readouterr().out
    assert f"Settings file: {settings_path(home)}" in out
    assert "text_encoder  Text encoder (18 B)" in out
    assert "vae  VAE (9 B)" in out
    assert out.count("not linked") == 2
    assert "anima-merger models link text_encoder FILE" in out
    assert "2 of 2 models are not ready" in out
    assert not settings_path(home).exists()
    assert not (home / "share").exists()


def test_the_data_folder_of_the_variable_is_searched_and_named(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(home / "data"))
    found = put(home / "data" / "models", "vae.safetensors", VAE_BYTES)

    assert main(["models"]) == 0

    out = capsys.readouterr().out
    assert "from the variable ANIMA_MERGER_DATA_DIR" in out
    assert f"found: {found}" in out


def test_files_found_in_the_known_folders_are_proposed_with_the_command(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    found = put(home / "ComfyUI" / "models" / "my vae", "vae.safetensors", VAE_BYTES)

    assert main(["models"]) == 0

    out = capsys.readouterr().out
    assert f"found: {found}" in out
    assert f"anima-merger models link vae '{found}'" in out
    assert not settings_path(home).exists()


def test_link_checks_the_file_and_saves_the_link(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = put(home / "mine", "any name.safetensors", VAE_BYTES)

    assert main(["models", "link", "vae", str(path)]) == 0

    assert f"Linked VAE: {path}" in capsys.readouterr().out
    link = saved_links(home)["vae"]
    assert link["path"] == str(path)
    assert link["sha256"] == VAE.sha256
    assert link["size"] == len(VAE_BYTES)
    assert path.read_bytes() == VAE_BYTES

    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert f"linked: {path}" in out
    assert "1 of 2 models are not ready" in out


def test_with_every_model_linked_the_summary_says_ready(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["models", "link", "vae", str(put(home, "v.safetensors", VAE_BYTES))])
    main(["models", "link", "text_encoder", str(put(home, "e.safetensors", ENCODER_BYTES))])
    capsys.readouterr()

    assert main(["models"]) == 0

    out = capsys.readouterr().out
    assert "All the models for the previews are ready." in out
    assert "found:" not in out


def test_linking_again_replaces_the_link(home: Path) -> None:
    main(["models", "link", "vae", str(put(home / "a", "v.safetensors", VAE_BYTES))])
    second = put(home / "b", "v.safetensors", VAE_BYTES)

    assert main(["models", "link", "vae", str(second)]) == 0

    assert saved_links(home)["vae"]["path"] == str(second)


def test_a_wrong_file_is_refused_and_nothing_is_saved(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wrong = put(home, "v.safetensors", b"x" * len(VAE_BYTES))

    assert main(["models", "link", "vae", str(wrong)]) == 1

    assert "another version of the model" in capsys.readouterr().err
    assert not settings_path(home).exists()


def test_an_unknown_model_name_is_an_error_that_lists_the_names(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models", "link", "unet", "/x.safetensors"]) == 1
    assert "text_encoder, vae" in capsys.readouterr().err
    assert main(["models", "unlink", "unet"]) == 1
    assert "text_encoder, vae" in capsys.readouterr().err


def test_broken_settings_stop_the_link_before_the_file_is_read(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings_path(home).parent.mkdir(parents=True)
    settings_path(home).write_text("{broken", encoding="utf-8")

    assert main(["models", "link", "vae", str(home / "none.safetensors")]) == 1

    assert "not valid JSON" in capsys.readouterr().err
    assert settings_path(home).read_text(encoding="utf-8") == "{broken"


def test_unlink_removes_the_link_and_leaves_the_file(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = put(home, "v.safetensors", VAE_BYTES)
    main(["models", "link", "vae", str(path)])
    capsys.readouterr()

    assert main(["models", "unlink", "vae"]) == 0

    out = capsys.readouterr().out
    assert "Unlinked VAE" in out
    assert "was not touched" in out
    assert saved_links(home) == {}
    assert path.exists()


def test_unlink_of_a_model_that_is_not_linked_says_so(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models", "unlink", "vae"]) == 0

    assert "VAE is not linked" in capsys.readouterr().out
    assert not settings_path(home).exists()


def test_a_changed_file_is_shown_as_to_check_again(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = put(home, "v.safetensors", VAE_BYTES)
    main(["models", "link", "vae", str(path)])
    os.utime(path, ns=(5, 5))
    capsys.readouterr()

    assert main(["models"]) == 0

    out = capsys.readouterr().out
    assert f"linked, but it must be checked again: {path}" in out
    assert "link another copy" in out
    assert "anima-merger models verify" in out


def test_a_file_that_is_gone_is_shown_with_what_to_do(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = put(home, "v.safetensors", VAE_BYTES)
    main(["models", "link", "vae", str(path)])
    path.unlink()
    capsys.readouterr()

    assert main(["models"]) == 0

    assert f"linked, but the file is no longer there: {path}" in capsys.readouterr().out


def test_verify_accepts_a_touched_file_with_the_same_content_and_saves_the_new_time(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = put(home, "v.safetensors", VAE_BYTES)
    main(["models", "link", "vae", str(path)])
    os.utime(path, ns=(5, 5))
    capsys.readouterr()

    assert main(["models", "verify"]) == 0

    assert f"VAE: the file is the expected one ({path})" in capsys.readouterr().out
    assert saved_links(home)["vae"]["mtime_ns"] == 5
    main(["models"])
    assert f"linked: {path}" in capsys.readouterr().out


def test_verify_of_unchanged_files_does_not_write_the_settings(home: Path) -> None:
    main(["models", "link", "vae", str(put(home, "v.safetensors", VAE_BYTES))])
    before = settings_path(home).stat().st_mtime_ns
    os.utime(settings_path(home), ns=(before - 10**9, before - 10**9))

    assert main(["models", "verify"]) == 0

    assert settings_path(home).stat().st_mtime_ns == before - 10**9


def test_verify_reports_a_changed_content_keeps_the_link_and_goes_on(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    encoder = put(home, "e.safetensors", ENCODER_BYTES)
    vae = put(home, "v.safetensors", VAE_BYTES)
    main(["models", "link", "text_encoder", str(encoder)])
    main(["models", "link", "vae", str(vae)])
    encoder.write_bytes(b"y" * len(ENCODER_BYTES))
    os.utime(vae, ns=(7, 7))
    capsys.readouterr()

    assert main(["models", "verify"]) == 1

    captured = capsys.readouterr()
    assert "another version of the model" in captured.err
    assert "anima-merger models link text_encoder FILE" in captured.err
    assert "anima-merger models unlink text_encoder" in captured.err
    assert "VAE: the file is the expected one" in captured.out
    links = saved_links(home)
    assert set(links) == {"text_encoder", "vae"}
    assert links["vae"]["mtime_ns"] == 7


def test_verify_without_links_says_so(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "verify"]) == 0

    assert "No model is linked" in capsys.readouterr().out


def test_ctrl_c_during_the_check_is_exit_130_and_saves_nothing(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("anima_merger.cli_models.verify_model_file", interrupted)

    assert main(["models", "link", "vae", str(put(home, "v.safetensors", VAE_BYTES))]) == 130

    assert "Cancelled" in capsys.readouterr().err
    assert not settings_path(home).exists()


def test_the_help_explains_the_actions(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "--help"]) == 0
    out = capsys.readouterr().out
    for word in ("link", "unlink", "verify", "SHA-256", "exit codes"):
        assert word in out


def test_the_command_is_listed_with_the_others(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--help"]) == 0
    out = " ".join(capsys.readouterr().out.split())
    assert "show, link or download the model files" in out
    assert "compare, setup, models, library, history, generate, grid, blocks, explore, gui." in out


def stale_link(home: Path) -> Path:
    """Add to the settings a link whose name is not in the catalog; return its path."""
    path = home / "old.safetensors"
    data = json.loads(settings_path(home).read_text(encoding="utf-8"))
    data["linked_models"].append(
        {"key": "old-model", "path": str(path), "size": 1, "sha256": "ab" * 32, "mtime_ns": 1}
    )
    settings_path(home).write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_link_of_a_model_the_app_no_longer_knows_is_shown_and_can_be_removed(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["models", "link", "vae", str(put(home, "v.safetensors", VAE_BYTES))])
    old = stale_link(home)
    capsys.readouterr()

    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "Links this version of the app does not use:" in out
    assert f"old-model: {old}" in out
    assert "anima-merger models unlink old-model" in out
    assert main(["models", "verify"]) == 0
    capsys.readouterr()

    assert main(["models", "unlink", "old-model"]) == 0

    assert f"Unlinked old-model: the file {old} was not touched." in capsys.readouterr().out
    assert set(saved_links(home)) == {"vae"}
    main(["models"])
    assert "does not use" not in capsys.readouterr().out


def test_settings_changed_during_the_check_are_not_lost(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    main(["models", "link", "text_encoder", str(put(home, "e.safetensors", ENCODER_BYTES))])

    def verify_while_another_run_writes(*args: object, **kwargs: object) -> object:
        stale_link(home)
        return verify_model_file(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "anima_merger.cli_models.verify_model_file", verify_while_another_run_writes
    )

    assert main(["models", "link", "vae", str(put(home, "v.safetensors", VAE_BYTES))]) == 0

    assert set(saved_links(home)) == {"text_encoder", "old-model", "vae"}


def test_verify_leaves_alone_a_link_that_was_changed_meanwhile(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = put(home / "a", "v.safetensors", VAE_BYTES)
    second = put(home / "b", "v.safetensors", VAE_BYTES)
    encoder = put(home, "e.safetensors", ENCODER_BYTES)
    main(["models", "link", "text_encoder", str(encoder)])
    main(["models", "link", "vae", str(first)])
    os.utime(first, ns=(5, 5))
    os.utime(encoder, ns=(6, 6))
    calls: list[object] = []

    def verify_while_another_run_relinks(*args: object, **kwargs: object) -> object:
        calls.append(args)
        if len(calls) == 2:  # the VAE: meanwhile the user links another copy and drops the other
            data = json.loads(settings_path(home).read_text(encoding="utf-8"))
            vae = next(link for link in data["linked_models"] if link["key"] == "vae")
            vae["path"] = str(second)
            data["linked_models"] = [vae]
            settings_path(home).write_text(json.dumps(data), encoding="utf-8")
        return verify_model_file(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(
        "anima_merger.cli_models.verify_model_file", verify_while_another_run_relinks
    )

    assert main(["models", "verify"]) == 0

    links = saved_links(home)
    assert set(links) == {"vae"}
    assert links["vae"]["path"] == str(second)
    assert links["vae"]["mtime_ns"] != 5


def test_verify_of_a_file_that_is_gone_fails_and_keeps_the_link(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = put(home, "v.safetensors", VAE_BYTES)
    main(["models", "link", "vae", str(path)])
    path.unlink()
    capsys.readouterr()

    assert main(["models", "verify"]) == 1

    err = capsys.readouterr().err
    assert "was not found" in err
    assert "The link was kept" in err
    assert set(saved_links(home)) == {"vae"}


def test_a_found_file_with_unusual_characters_gets_no_command_to_paste(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    put(home / "ComfyUI" / "models" / "odd\x1b[31m", "vae.safetensors", VAE_BYTES)

    assert main(["models"]) == 0

    out = capsys.readouterr().out
    assert "\x1b" not in out
    assert "found:" in out
    assert "unusual characters" in out
    assert "to link it:" not in out


# --- download --------------------------------------------------------------------------------


class FakeDownload:
    """Stands for the network: writes the file the catalog expects, or fails as told."""

    def __init__(self, content: bytes = VAE_BYTES, error: BaseException | None = None) -> None:
        self.content = content
        self.error = error
        self.calls: list[tuple[str, str, Path]] = []

    def __call__(
        self, model: CatalogModel, url: str, folder: Path, **_options: object
    ) -> LinkedModel:
        self.calls.append((model.key, url, folder))
        if self.error is not None:
            raise self.error
        return verify_model_file(model, put(folder, model.filename, self.content))


@pytest.fixture
def download(home: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDownload:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(home / "data"))
    fake = FakeDownload()
    monkeypatch.setattr("anima_merger.cli_models.download_model", fake)
    monkeypatch.setattr(
        "anima_merger.cli_models.source_url", lambda model: f"https://huggingface.co/{model.key}"
    )
    return fake


def test_download_fetches_the_file_into_the_models_folder_and_links_it(
    home: Path, download: FakeDownload, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models", "download", "vae"]) == 0

    dest = home / "data" / "models" / "vae.safetensors"
    assert download.calls == [("vae", "https://huggingface.co/vae", home / "data" / "models")]
    out = capsys.readouterr().out
    assert "Downloading VAE (9 B) from https://huggingface.co" in out
    assert f"Downloaded and linked VAE: {dest}" in out
    assert saved_links(home)["vae"]["path"] == str(dest)


def test_download_of_a_model_that_is_ready_does_nothing(
    home: Path, download: FakeDownload, capsys: pytest.CaptureFixture[str]
) -> None:
    path = put(home / "mine", "vae.safetensors", VAE_BYTES)
    assert main(["models", "link", "vae", str(path)]) == 0
    capsys.readouterr()

    assert main(["models", "download", "vae"]) == 0

    assert f"VAE is already linked ({path}): nothing to download." in capsys.readouterr().out
    assert download.calls == []
    assert not (home / "data").exists()


def test_a_failed_download_is_exit_1_and_saves_nothing(
    home: Path, download: FakeDownload, capsys: pytest.CaptureFixture[str]
) -> None:
    download.error = ModelDownloadError("the download failed. Run the command again")

    assert main(["models", "download", "vae"]) == 1

    assert "the download failed" in capsys.readouterr().err
    assert not settings_path(home).exists()


def test_ctrl_c_during_the_download_is_exit_130_and_says_it_can_go_on(
    home: Path, download: FakeDownload, capsys: pytest.CaptureFixture[str]
) -> None:
    download.error = KeyboardInterrupt()

    assert main(["models", "download", "vae"]) == 130

    assert "run the same command to go on from where it stopped" in capsys.readouterr().err
    assert not settings_path(home).exists()


def test_download_of_an_unknown_name_is_an_error(
    home: Path, download: FakeDownload, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models", "download", "checkpoint"]) == 1

    assert "Use one of: text_encoder, vae" in capsys.readouterr().err
    assert download.calls == []


def test_a_model_without_an_address_is_an_error_before_anything_is_made(
    home: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(home / "data"))
    monkeypatch.setattr(
        model_catalog, "CATALOG", (CatalogModel("other", "Other", "o.safetensors", 1, "ab" * 32),)
    )

    assert main(["models", "download", "other"]) == 1

    assert "cannot be downloaded by the app" in capsys.readouterr().err
    assert not (home / "data").exists()


def test_settings_changed_during_the_download_are_not_lost(
    home: Path, download: FakeDownload, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = put(home / "mine", "encoder.safetensors", ENCODER_BYTES)

    def slow(model: CatalogModel, url: str, folder: Path, **options: object) -> LinkedModel:
        assert main(["models", "link", "text_encoder", str(encoder)]) == 0
        return download(model, url, folder, **options)

    monkeypatch.setattr("anima_merger.cli_models.download_model", slow)

    assert main(["models", "download", "vae"]) == 0

    assert set(saved_links(home)) == {"text_encoder", "vae"}


def test_a_download_that_cannot_be_remembered_says_how_to_link_the_file(
    home: Path,
    download: FakeDownload,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(_path: Path, _settings: object) -> Path:
        raise SettingsError("the settings file could not be written")

    monkeypatch.setattr("anima_merger.cli_models.save_settings", broken)

    assert main(["models", "download", "vae"]) == 1

    dest = home / "data" / "models" / "vae.safetensors"
    err = " ".join(capsys.readouterr().err.split())
    assert "the settings file could not be written." in err
    assert "The file was downloaded and is in its place: link it with" in err
    assert f"'anima-merger models link vae {dest}'" in err
    assert dest.read_bytes() == VAE_BYTES


def test_a_model_that_is_not_ready_is_shown_with_the_download_command(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["models"]) == 0

    out = capsys.readouterr().out
    assert "or download it: anima-merger models download vae" in out


def test_the_help_explains_the_download(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "--help"]) == 0

    out = " ".join(capsys.readouterr().out.split())
    assert "anima-merger models download NAME" in out
    assert "huggingface.co" in out
    assert "never downloads anything by itself" in out


def test_the_usage_names_the_download() -> None:
    assert "models [link NAME FILE | unlink NAME | verify | download NAME]" in (cli.__doc__ or "")
