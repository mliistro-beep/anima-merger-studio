"""Where the images go: the pictures folder of the user, the fallback, and the risky places."""

import errno
import os
from datetime import datetime
from pathlib import Path

import pytest

from anima_merger.cli_generate_context import load_context
from anima_merger.cli_generate_output import resolve_output
from anima_merger.core.errors import AnimaMergerError
from anima_merger.runtime.images_dir import (
    IMAGES_FOLDER_NAME,
    RiskyPlace,
    images_folder,
    pictures_dir,
    risky_place,
    unusable_reason,
)
from anima_merger.runtime.paths import RuntimePaths
from anima_merger.runtime.settings import Settings


def _user_dirs(home: Path, line: str) -> None:
    (home / ".config").mkdir(exist_ok=True)
    (home / ".config" / "user-dirs.dirs").write_text(f"# c\n{line}\n", encoding="utf-8")


@pytest.mark.parametrize("platform", ["linux", "darwin", "win32"])
def test_the_pictures_folder_of_the_home_is_used_when_it_is_there(
    tmp_path: Path, platform: str
) -> None:
    (tmp_path / "Pictures").mkdir()

    assert pictures_dir(platform, {}, tmp_path) == tmp_path / "Pictures"


def test_without_a_pictures_folder_there_is_none(tmp_path: Path) -> None:
    assert pictures_dir("linux", {}, tmp_path) is None


@pytest.mark.parametrize("value", ['"$HOME/Immagini"', '"{home}/Immagini"'])
def test_linux_reads_the_name_the_desktop_uses(tmp_path: Path, value: str) -> None:
    (tmp_path / "Immagini").mkdir()
    _user_dirs(tmp_path, "XDG_PICTURES_DIR=" + value.replace("{home}", str(tmp_path)))

    assert pictures_dir("linux", {}, tmp_path) == tmp_path / "Immagini"


@pytest.mark.parametrize("value", ['"$HOME/"', '"$HOME"', '"relative"', '"$HOME/gone"', "broken"])
def test_a_value_that_names_no_folder_of_pictures_is_not_used(tmp_path: Path, value: str) -> None:
    (tmp_path / "Pictures").mkdir()
    _user_dirs(tmp_path, f"XDG_PICTURES_DIR={value}")

    expected = tmp_path / "Pictures" if value in ("broken", '"relative"') else None
    assert pictures_dir("linux", {}, tmp_path) == expected


def test_a_desktop_file_that_cannot_be_read_is_not_an_error(tmp_path: Path) -> None:
    (tmp_path / ".config" / "user-dirs.dirs").mkdir(parents=True)
    (tmp_path / "Pictures").mkdir()

    assert pictures_dir("linux", {}, tmp_path) == tmp_path / "Pictures"


def test_the_config_folder_of_the_environment_is_followed(tmp_path: Path) -> None:
    config = tmp_path / "conf"
    config.mkdir()
    (tmp_path / "Foto").mkdir()
    (config / "user-dirs.dirs").write_text('XDG_PICTURES_DIR="$HOME/Foto"', encoding="utf-8")

    found = pictures_dir("linux", {"XDG_CONFIG_HOME": str(config)}, tmp_path)

    assert found == tmp_path / "Foto"


def test_the_folder_chosen_in_the_settings_wins(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path / "data", pictures=tmp_path)

    assert images_folder(Settings(images_dir=tmp_path / "x"), paths) == tmp_path / "x"


def test_the_default_is_a_folder_of_the_app_among_the_pictures(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path / "data", pictures=tmp_path / "Pictures")

    assert images_folder(Settings(), paths) == tmp_path / "Pictures" / IMAGES_FOLDER_NAME


def test_without_pictures_the_default_stays_in_the_data_folder(tmp_path: Path) -> None:
    paths = RuntimePaths(tmp_path / "data")

    assert images_folder(Settings(), paths) == paths.generated_dir


def test_the_command_and_the_page_write_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "conf"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    (tmp_path / "Pictures").mkdir()
    context = load_context()

    out = resolve_output(
        None, context.settings, context.paths, "m", 1, lambda: datetime(2026, 1, 1)
    )

    assert out.parent == tmp_path / "Pictures" / IMAGES_FOLDER_NAME
    assert not out.parent.exists()  # nothing is made by looking


@pytest.mark.parametrize(
    ("folder", "env", "platform", "expected"),
    [
        ("/home/u/.cache/x", {}, "linux", RiskyPlace.CACHE),
        ("/home/u/.cache", {}, "linux", RiskyPlace.CACHE),
        ("/big/cache/x", {"XDG_CACHE_HOME": "/big/cache"}, "linux", RiskyPlace.CACHE),
        ("/home/u/Library/Caches/x", {}, "darwin", RiskyPlace.CACHE),
        ("/tmp/x", {}, "linux", RiskyPlace.TEMPORARY),
        ("/run/user/1000/pics", {}, "linux", RiskyPlace.TEMPORARY),
        ("/ram/pics", {"XDG_RUNTIME_DIR": "/ram"}, "linux", RiskyPlace.TEMPORARY),
        ("/var/tmp", {}, "linux", RiskyPlace.TEMPORARY),
        ("/scratch/x", {"TMPDIR": "/scratch"}, "linux", RiskyPlace.TEMPORARY),
        ("/home/u/T/x", {"TEMP": "/home/u/T"}, "win32", RiskyPlace.TEMPORARY),
        ("/home/u/Pictures/.cached", {}, "linux", None),
        ("/home/u/tmp", {}, "linux", None),
        ("/home/u/Pictures", {"TMPDIR": "relative"}, "linux", None),
    ],
)
def test_places_where_files_are_hidden_or_deleted_are_recognised(
    folder: str, env: dict[str, str], platform: str, expected: RiskyPlace | None
) -> None:
    assert risky_place(Path(folder), platform, env, Path("/home/u")) is expected


def test_a_link_into_a_cache_folder_is_recognised(tmp_path: Path) -> None:
    real = tmp_path / ".cache" / "images"
    real.mkdir(parents=True)
    link = tmp_path / "images"
    link.symlink_to(real)

    assert risky_place(link, "linux", {"XDG_CACHE_HOME": ""}, tmp_path) is RiskyPlace.CACHE


@pytest.mark.parametrize(
    ("lines", "name"),
    [
        ('XDG_PICTURES_DIR="$HOME/Foto" # mine', "Foto"),
        ('XDG_PICTURES_DIR="$HOME/a\\"b"', 'a"b'),
        ('XDG_PICTURES_DIR="$HOME/a\\$b"', "a$b"),
        ('XDG_PICTURES_DIR="$HOME/Old"\nXDG_PICTURES_DIR="$HOME/New"', "New"),
        ('XDG_PICTURES_DIR="$HOME/Old"\nXDG_PICTURES_DIR="relative"', "Old"),
    ],
)
def test_the_desktop_file_is_read_as_a_shell_would(tmp_path: Path, lines: str, name: str) -> None:
    for folder in ("Old", name):
        (tmp_path / folder).mkdir(exist_ok=True)
    _user_dirs(tmp_path, lines)

    assert pictures_dir("linux", {}, tmp_path) == tmp_path / name


def test_the_real_path_of_a_linked_cache_is_recognised_when_links_are_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    home = Path("/home/u")
    links = {str(home / ".cache"): "/big"}  # no real folder: the tests may run in a cache folder
    monkeypatch.setattr(
        "anima_merger.runtime.images_dir.os.path.realpath",
        lambda path: links.get(str(path), str(path)),
    )

    assert risky_place(Path("/big/pics"), "linux", {}, home) is RiskyPlace.CACHE
    assert risky_place(Path("/big/pics"), "linux", {}, home, follow_links=False) is None


def test_without_following_links_the_disk_is_not_touched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: object) -> str:
        raise AssertionError("the disk was read")

    monkeypatch.setattr("anima_merger.runtime.images_dir.os.path.realpath", refuse)

    place = risky_place(Path("/home/u/.cache/x"), "linux", {}, tmp_path, follow_links=False)

    assert place is RiskyPlace.CACHE


def test_a_data_folder_given_by_the_variable_keeps_the_images_inside_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "conf"))
    monkeypatch.setenv("ANIMA_MERGER_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "Pictures").mkdir()

    context = load_context()

    assert images_folder(context.settings, context.paths) == tmp_path / "data" / "generated"


def test_a_folder_that_could_not_be_made_is_refused_before_the_run(tmp_path: Path) -> None:
    closed = tmp_path / "Pictures"
    closed.mkdir()
    closed.chmod(0o500)
    paths = RuntimePaths(tmp_path / "data", pictures=closed)
    try:
        if os.access(closed, os.W_OK):
            pytest.skip("this user writes everywhere")
        with pytest.raises(AnimaMergerError, match="could not be made"):
            resolve_output(None, Settings(), paths, "m", 1, lambda: datetime(2026, 1, 1))
    finally:
        closed.chmod(0o700)


def test_a_parent_that_is_a_file_is_refused_before_the_run(tmp_path: Path) -> None:
    (tmp_path / "file").write_bytes(b"x")
    settings = Settings(images_dir=tmp_path / "file" / "pics")
    paths = RuntimePaths(tmp_path / "data")

    with pytest.raises(AnimaMergerError, match="could not be made"):
        resolve_output(None, settings, paths, "m", 1, lambda: datetime(2026, 1, 1))


def test_a_folder_is_usable_when_it_or_its_nearest_parent_can_be_written(tmp_path: Path) -> None:
    (tmp_path / "file").write_bytes(b"x")
    (tmp_path / "link").symlink_to(tmp_path / "gone")

    assert unusable_reason(tmp_path) is None
    assert unusable_reason(tmp_path / "a" / "b") is None
    assert unusable_reason(tmp_path / "file" / "b") == errno.ENOTDIR
    assert unusable_reason(tmp_path / "link") == errno.ENOTDIR


def test_a_name_that_no_folder_can_have_is_not_usable(tmp_path: Path) -> None:
    assert unusable_reason(tmp_path / ("x" * 300)) == errno.ENAMETOOLONG
    assert unusable_reason(tmp_path / "a\0b") == errno.EINVAL


def test_a_folder_that_cannot_be_looked_at_is_an_answer_and_not_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_path: Path) -> bool:  # as Path.is_dir of Python 3.12 does without permission
        raise PermissionError("no")

    monkeypatch.setattr(Path, "is_dir", refuse)

    assert unusable_reason(tmp_path) is None
    assert pictures_dir("linux", {}, tmp_path) is None


def test_without_any_part_that_is_there_a_folder_is_not_usable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def gone(_path: object) -> os.stat_result:
        raise FileNotFoundError(errno.ENOENT, "gone")

    monkeypatch.setattr("anima_merger.runtime.images_dir.os.lstat", gone)

    assert unusable_reason(tmp_path) == errno.ENOENT


def test_started_from_the_launcher_the_images_stay_in_the_app_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("ANIMA_MERGER_DATA_DIR", raising=False)
    monkeypatch.setenv("ANIMA_MERGER_HOME", str(tmp_path / "app"))
    (tmp_path / "Pictures").mkdir()

    context = load_context()

    assert images_folder(context.settings, context.paths) == tmp_path / "app" / "data" / "generated"
