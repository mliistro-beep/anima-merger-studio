"""The messages of the runtime modules the Settings page shows: Italian in the Italian window,
English everywhere else (the command line never sets a language), and the launcher path still
runs with the standard library only."""

import json
import os
import subprocess  # nosec B404 - the tests start the app's own interpreter
import sys
from pathlib import Path

import pytest

from anima_merger.core.messages import message_t
from anima_merger.i18n import N_, set_language
from anima_merger.runtime import data_dir_access
from anima_merger.runtime.data_dir import DataDirError, check_data_dir, chosen_data_dir
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import InvalidSettings, SettingsError, load_settings
from anima_merger.runtime.settings_edit import edit_settings, settings_warnings

SRC = Path(__file__).resolve().parents[2] / "src"


def write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_damaged_settings_file_is_explained_in_italian(tmp_path: Path) -> None:
    path = write(tmp_path / "settings.json", {"version": 1, "data_dir": "relative/dir"})
    set_language("it")

    with pytest.raises(InvalidSettings) as raised:
        load_settings(path)

    text = str(raised.value)
    assert "deve essere un percorso completo, non relativo" in text
    assert "Correggi il file a mano" in text
    assert "must be" not in text
    assert "Value error" not in text


def test_a_newer_settings_file_is_explained_in_italian(tmp_path: Path) -> None:
    path = write(tmp_path / "settings.json", {"version": 9})
    set_language("it")

    with pytest.raises(SettingsError, match="versione 9"):
        load_settings(path)


def test_an_unreadable_settings_file_is_explained_in_italian(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("{not json", encoding="utf-8")
    set_language("it")

    with pytest.raises(SettingsError, match="non è un JSON valido"):
        load_settings(path)


def test_the_same_files_are_explained_in_english_by_default(tmp_path: Path) -> None:
    path = write(tmp_path / "settings.json", {"version": 1, "data_dir": "relative/dir"})

    with pytest.raises(InvalidSettings, match="it must be a full path, not a relative one"):
        load_settings(path)


def test_a_relative_data_folder_typed_in_the_page_is_italian_from_end_to_end() -> None:
    from anima_merger.runtime.settings import Settings

    set_language("it")

    with pytest.raises(SettingsError) as raised:
        edit_settings(
            Settings(),
            data_dir="relative/dir",
            images_dir="",
            gpu_index=None,
            explanation_language=None,
        )

    assert str(raised.value).startswith("Cartella dei dati: deve essere un percorso completo")
    assert "Indica il percorso completo di una cartella" in str(raised.value)


def test_the_data_folder_errors_are_italian(tmp_path: Path) -> None:
    set_language("it")

    with pytest.raises(DataDirError, match="la radice di un disco"):
        check_data_dir(Path(Path.cwd().anchor))
    with pytest.raises(DataDirError, match="La variabile ANIMA_MERGER_DATA_DIR non è un percorso"):
        chosen_data_dir({"ANIMA_MERGER_DATA_DIR": "relative"}, None, tmp_path)


def test_a_data_folder_that_is_a_file_is_explained_in_italian(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("x", encoding="utf-8")
    set_language("it")

    with pytest.raises(DataDirError, match="non è una cartella"):
        check_data_dir(blocker / "data")


def test_the_access_warnings_are_italian(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = tmp_path / "config"
    folder.mkdir()
    folder.chmod(0o777)
    monkeypatch.setattr(data_dir_access, "_filesystem_type", lambda _folder: "ext4")
    set_language("it")

    warnings = settings_warnings(folder / "settings.json")

    assert warnings
    assert "altri utenti di questo computer possono scrivere" in warnings[0]
    assert "Rendila scrivibile solo da te" in warnings[0]
    folder.chmod(0o700)


def test_a_data_folder_of_another_user_is_refused_in_italian(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(data_dir_access, "_current_user", lambda: os.geteuid() + 1)
    set_language("it")

    with pytest.raises(DataDirError, match="appartiene a un altro utente"):
        data_dir_access.check_data_dir_access(RuntimePaths(tmp_path))


def test_message_t_fills_both_texts_and_keeps_the_layout(tmp_path: Path) -> None:
    text = message_t(tmp_path, N_("the file {name} is gone"), N_("Restore {name}"), name="a")

    assert text == f"{str(tmp_path)!r}: the file a is gone. Restore a"


def test_the_command_line_prints_english_whatever_the_saved_language(tmp_path: Path) -> None:
    config = tmp_path / "config"
    (config / "anima-merger-studio").mkdir(parents=True)
    write(
        config / "anima-merger-studio" / "settings.json",
        {"version": 1, "explanation_language": "it", "data_dir": "relative"},
    )
    env = {**os.environ, "XDG_CONFIG_HOME": str(config), "LANG": "it_IT.UTF-8"}

    done = subprocess.run(  # noqa: S603  # nosec B603 - the interpreter running the tests
        [sys.executable, "-m", "anima_merger", "setup"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert "it must be a full path, not a relative one" in done.stderr
    assert "deve essere" not in done.stderr


def test_the_launcher_path_needs_no_pydantic() -> None:
    """The launcher imports these modules with the system Python, before the venv exists."""
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import anima_merger.bootstrap.launch, anima_merger.runtime.data_dir_access;"
        "from anima_merger.i18n import t; assert t('x {a}', a=1) == 'x 1';"
        "assert 'pydantic' not in sys.modules, sorted(m for m in sys.modules if 'pydantic' in m)"
    )

    done = subprocess.run(  # noqa: S603  # nosec B603 - the interpreter running the tests
        [sys.executable, "-S", "-c", code, str(SRC)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )

    assert done.returncode == 0, done.stderr


def test_a_variable_longer_than_the_limit_is_refused_in_both_languages(tmp_path: Path) -> None:
    long_value = "/" + "a" * 5000

    with pytest.raises(DataDirError, match="is longer than 4096 characters"):
        chosen_data_dir({"ANIMA_MERGER_DATA_DIR": long_value}, None, tmp_path)
    set_language("it")
    with pytest.raises(DataDirError, match="è più lunga di 4096 caratteri"):
        chosen_data_dir({"ANIMA_MERGER_DATA_DIR": long_value}, None, tmp_path)


def test_more_than_three_problems_say_how_many_are_left(tmp_path: Path) -> None:
    path = write(
        tmp_path / "settings.json",
        {"version": 1, "gpu_index": 99, "data_dir": "x", "images_dir": "y", "extra": 1},
    )

    with pytest.raises(InvalidSettings, match="and 1 more"):
        load_settings(path)
    set_language("it")
    with pytest.raises(InvalidSettings, match="e altri 1"):
        load_settings(path)


def test_a_json_that_is_too_deep_is_explained(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text("[" * 100_000, encoding="utf-8")

    with pytest.raises(InvalidSettings, match=r"not valid JSON \("):
        load_settings(path)
