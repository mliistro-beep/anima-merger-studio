"""`python3 launcher.py --add-to-menu`: the entry in the menu of the applications (M5f1)."""

import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from anima_merger.bootstrap.launch import EXIT_FAILED, launch
from anima_merger.bootstrap.menu_entry import (
    ADD_TO_MENU,
    APP_FOLDER_KEY,
    ICON_FILE,
    MenuEntryError,
    add_to_menu,
    entry_text,
    menu_entry_path,
    our_entry,
)
from tests.unit.test_bootstrap_old_data_prompt import Console

PYTHON = "/usr/bin/python3"
REPO = Path(__file__).parents[2]


def an_app(home: Path, name: str = "app") -> Path:
    app = home / name
    (app / ICON_FILE).parent.mkdir(parents=True)
    (app / ICON_FILE).write_text("<svg/>", encoding="utf-8")
    (app / "launcher.py").write_text("# launcher\n", encoding="utf-8")
    return app


def entries(home: Path) -> Path:
    return home / ".local" / "share" / "applications"


def values(text: str) -> dict[str, str]:
    lines = [line for line in text.splitlines() if "=" in line]
    return dict(line.split("=", 1) for line in lines)


def run(home: Path, console: Console, *arguments: str, platform: str = "linux") -> int:
    return launch(
        (ADD_TO_MENU, *arguments),
        home / "app",
        {},
        home,
        platform=platform,
        run_app=console.run_app,
        out=console.out.append,
        err=console.err.append,
        ask=console.ask,
        interactive=lambda: console.interactive,
        python=PYTHON,
    )


def test_the_icon_of_the_app_is_an_svg_in_the_package() -> None:
    root = ET.parse(REPO / ICON_FILE).getroot()  # noqa: S314 - our own file

    assert root.tag == "{http://www.w3.org/2000/svg}svg"


def test_the_entry_goes_in_the_applications_folder_of_the_user(tmp_path: Path) -> None:
    assert menu_entry_path({}, tmp_path) == entries(tmp_path) / "anima-merger-studio.desktop"


def test_xdg_data_home_moves_the_entry(tmp_path: Path) -> None:
    chosen = tmp_path / "share"

    path = menu_entry_path({"XDG_DATA_HOME": str(chosen)}, tmp_path)

    assert path == chosen / "applications" / "anima-merger-studio.desktop"


def test_a_relative_xdg_data_home_is_ignored_as_the_specification_says(tmp_path: Path) -> None:
    path = menu_entry_path({"XDG_DATA_HOME": "share"}, tmp_path)

    assert path.parent == entries(tmp_path)


def test_the_entry_starts_the_launcher_with_the_python_of_the_system(tmp_path: Path) -> None:
    app = an_app(tmp_path)

    fields = values(entry_text(app, PYTHON))

    assert fields["Type"] == "Application"
    assert fields["Name"] == "Anima Merger Studio"
    assert fields["Exec"] == f"{PYTHON} {app / 'launcher.py'}"
    assert fields["TryExec"] == PYTHON
    assert fields["Path"] == str(app)
    assert fields["Icon"] == str(app / ICON_FILE)
    assert fields["Terminal"] == "false"
    assert fields["Categories"] == "Graphics;"
    assert fields[APP_FOLDER_KEY] == str(app)


def test_a_folder_with_spaces_and_signs_is_quoted_in_exec(tmp_path: Path) -> None:
    app = an_app(tmp_path, 'my "AI" $tools 100%')

    fields = values(entry_text(app, PYTHON))

    launcher = str(app / "launcher.py").replace('"', '\\\\"').replace("$", "\\\\$")
    assert fields["Exec"] == f'{PYTHON} "{launcher.replace("%", "%%")}"'


def test_a_folder_with_a_line_end_is_refused(tmp_path: Path) -> None:
    app = an_app(tmp_path, "two\nlines")

    with pytest.raises(MenuEntryError, match="line"):
        entry_text(app, PYTHON)


@pytest.mark.skipif(shutil.which("desktop-file-validate") is None, reason="no validator")
def test_the_entry_passes_the_freedesktop_validator(tmp_path: Path) -> None:
    app = an_app(tmp_path, 'my "AI" tools')
    entry = tmp_path / "anima-merger-studio.desktop"
    entry.write_text(entry_text(app, PYTHON), encoding="utf-8")

    result = subprocess.run(  # noqa: S603 - fixed tool, our file
        ["desktop-file-validate", str(entry)], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_adds_the_entry_and_says_where(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    console = Console()

    assert run(tmp_path, console) == 0

    entry = entries(tmp_path) / "anima-merger-studio.desktop"
    assert values(entry.read_text(encoding="utf-8"))[APP_FOLDER_KEY] == str(app)
    assert not list(entries(tmp_path).glob("*.partial"))
    assert any("Anima Merger Studio" in line for line in console.out)
    assert any(str(entry) in line for line in console.out)
    assert console.started == []


def test_adding_again_replaces_our_own_entry(tmp_path: Path) -> None:
    an_app(tmp_path)
    run(tmp_path, Console())

    assert run(tmp_path, Console()) == 0

    assert len(list(entries(tmp_path).iterdir())) == 1


def test_an_entry_of_another_copy_of_the_app_is_replaced_and_named(tmp_path: Path) -> None:
    other = an_app(tmp_path, "other")
    entry = menu_entry_path({}, tmp_path)
    entry.parent.mkdir(parents=True)
    entry.write_text(entry_text(other, PYTHON), encoding="utf-8")
    app = an_app(tmp_path)
    console = Console()

    assert run(tmp_path, console) == 0

    assert values(entry.read_text(encoding="utf-8"))[APP_FOLDER_KEY] == str(app)
    assert any(str(other) in line for line in console.out)


def test_a_file_not_written_by_the_app_is_left_untouched(tmp_path: Path) -> None:
    an_app(tmp_path)
    entry = menu_entry_path({}, tmp_path)
    entry.parent.mkdir(parents=True)
    entry.write_text("[Desktop Entry]\nName=Mine\n", encoding="utf-8")
    console = Console()

    assert run(tmp_path, console) == EXIT_FAILED

    assert entry.read_text(encoding="utf-8") == "[Desktop Entry]\nName=Mine\n"
    assert any("not written by" in line for line in console.err)


def test_a_missing_icon_stops_with_what_to_do(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    (app / ICON_FILE).unlink()
    console = Console()

    assert run(tmp_path, console) == EXIT_FAILED

    assert not menu_entry_path({}, tmp_path).exists()
    assert any("icon" in line for line in console.err)


def test_a_folder_that_cannot_be_written_stops_with_what_to_do(tmp_path: Path) -> None:
    an_app(tmp_path)
    entries(tmp_path).parent.mkdir(parents=True)
    entries(tmp_path).write_text("a file, not a folder", encoding="utf-8")
    console = Console()

    assert run(tmp_path, console) == EXIT_FAILED

    assert any("could not be written" in line for line in console.err)


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_other_systems_are_told_it_is_for_linux_only(tmp_path: Path, platform: str) -> None:
    an_app(tmp_path)
    console = Console()

    assert run(tmp_path, console, platform=platform) == EXIT_FAILED

    assert not entries(tmp_path).exists()
    assert any("Linux" in line for line in console.err)


def test_nothing_may_follow_the_option(tmp_path: Path) -> None:
    an_app(tmp_path)
    console = Console()

    assert run(tmp_path, console, "gui") == EXIT_FAILED

    assert not entries(tmp_path).exists()


def test_our_entry_is_found_only_when_it_points_to_this_app(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    other = an_app(tmp_path, "other")
    entry = menu_entry_path({}, tmp_path)
    entry.parent.mkdir(parents=True)

    assert our_entry(app, {}, tmp_path) is None
    entry.write_text(entry_text(other, PYTHON), encoding="utf-8")
    assert our_entry(app, {}, tmp_path) is None
    entry.write_text(entry_text(app, PYTHON), encoding="utf-8")
    assert our_entry(app, {}, tmp_path) == entry
    entry.write_text("[Desktop Entry]\nName=Mine\n", encoding="utf-8")
    assert our_entry(app, {}, tmp_path) is None


def test_add_to_menu_writes_the_file_readable_by_the_menu(tmp_path: Path) -> None:
    app = an_app(tmp_path)

    lines: list[str] = []

    entry = add_to_menu(app, {}, tmp_path, "linux", PYTHON, lines.append, lines.append)

    assert entry.stat().st_mode & 0o777 == 0o644


def test_the_launcher_passes_its_own_python(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    an_app(tmp_path)
    monkeypatch.setattr(sys, "executable", "/opt/python3.13")
    console = Console()

    launch(
        (ADD_TO_MENU,),
        tmp_path / "app",
        {},
        tmp_path,
        platform="linux",
        out=console.out.append,
        err=console.err.append,
        interactive=lambda: False,
    )

    assert values(menu_entry_path({}, tmp_path).read_text(encoding="utf-8"))["TryExec"] == (
        "/opt/python3.13"
    )


def test_a_link_left_at_the_partial_path_is_not_followed(tmp_path: Path) -> None:
    an_app(tmp_path)
    precious = tmp_path / "precious.txt"
    precious.write_text("mine", encoding="utf-8")
    precious.chmod(0o600)
    entry = menu_entry_path({}, tmp_path)
    entry.parent.mkdir(parents=True)
    entry.with_name(entry.name + ".partial").symlink_to(precious)

    assert run(tmp_path, Console()) == 0

    assert precious.read_text(encoding="utf-8") == "mine"
    assert precious.stat().st_mode & 0o777 == 0o600
    assert APP_FOLDER_KEY in entry.read_text(encoding="utf-8")
    assert not entry.with_name(entry.name + ".partial").exists()


def test_a_folder_name_that_is_not_text_stops_with_what_to_do(tmp_path: Path) -> None:
    app = an_app(tmp_path, "bad\udcff")

    with pytest.raises(MenuEntryError, match="plain name"):
        entry_text(app, PYTHON)


def test_a_python_of_a_virtual_environment_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    an_app(tmp_path)
    monkeypatch.setattr(sys, "prefix", "/home/u/venv")
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    console = Console()

    assert run(tmp_path, console) == 0

    assert any("virtual environment" in line for line in console.err)
