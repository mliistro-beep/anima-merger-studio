"""`python3 launcher.py --uninstall`: what it lists, keeps and deletes (M5r9d)."""

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from anima_merger.bootstrap import uninstall as uninstall_module
from anima_merger.bootstrap.launch import EXIT_FAILED, launch
from anima_merger.bootstrap.menu_entry import entry_text, menu_entry_path
from anima_merger.bootstrap.uninstall import (
    FOLDER_FIELDS,
    FOLDER_LISTS,
    UNINSTALL,
    external_folders,
    plan_uninstall,
)
from tests.unit.test_bootstrap_old_data_prompt import (
    Console,
    an_old_install,
    old_config,
    old_root,
)


@pytest.fixture(autouse=True)
def _keep_the_working_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uninstalling may leave the folder of the app it is in: the next tests need theirs back."""
    monkeypatch.chdir(Path.cwd())


def an_app(home: Path, *, git: bool = False) -> Path:
    app = home / "app"
    (app / "src" / "anima_merger" / "bootstrap").mkdir(parents=True, exist_ok=True)
    (app / "launcher.py").write_text("# launcher\n", encoding="utf-8")
    (app / "data" / "venv").mkdir(parents=True)
    (app / "data" / "venv" / "python").write_bytes(b"x" * 2048)
    (app / "data" / "config").mkdir()
    if git:
        (app / ".git").mkdir()
    return app


def settings(app: Path, **fields: object) -> None:
    text = json.dumps(fields)
    (app / "data" / "config" / "settings.json").write_text(text, encoding="utf-8")


def run(home: Path, console: Console, *arguments: str, **environment: str) -> int:
    return launch(
        (UNINSTALL, *arguments),
        home / "app",
        environment,
        home,
        platform="linux",
        run_app=console.run_app,
        out=console.out.append,
        err=console.err.append,
        ask=console.ask,
        interactive=lambda: console.interactive,
    )


def test_deletes_the_app_folder_after_the_word_delete(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    console = Console("delete")

    assert run(tmp_path, console) == 0

    assert not app.exists()
    assert console.started == []
    assert "Deleted" in console.text


def test_lists_the_data_with_their_size_before_asking(tmp_path: Path) -> None:
    an_app(tmp_path)
    (tmp_path / "app" / "data" / "library.json").write_text("{}", encoding="utf-8")
    console = Console()

    run(tmp_path, console)

    assert "venv" in console.text
    assert "library.json" in console.text
    assert "KB" in console.text or "MB" in console.text
    assert console.questions and "delete" in console.questions[0]


@pytest.mark.parametrize("answer", ["y", "yes", "", "DELETE "])
def test_any_other_answer_deletes_nothing(tmp_path: Path, answer: str) -> None:
    app = an_app(tmp_path)
    console = Console(answer)

    assert run(tmp_path, console) == 0

    assert (app / "data" / "venv").is_dir()
    assert "Nothing was deleted" in console.text


def test_no_answer_deletes_nothing(tmp_path: Path) -> None:
    app = an_app(tmp_path)

    run(tmp_path, Console())

    assert (app / "data").is_dir()


def test_without_a_terminal_it_stops_and_deletes_nothing(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    console = Console("delete", interactive=False)

    assert run(tmp_path, console) == EXIT_FAILED

    assert console.questions == []
    assert (app / "data").is_dir()
    assert "terminal" in console.text


def test_a_git_checkout_keeps_its_code_and_loses_only_data(tmp_path: Path) -> None:
    app = an_app(tmp_path, git=True)
    console = Console("delete")

    assert run(tmp_path, console) == 0

    assert not (app / "data").exists()
    assert (app / "launcher.py").is_file()
    assert (app / ".git").is_dir()
    assert "git" in console.text


def test_the_old_folders_of_the_system_go_too(tmp_path: Path) -> None:
    an_app(tmp_path)
    an_old_install(tmp_path)
    console = Console("delete")

    run(tmp_path, console)

    assert not old_root(tmp_path).exists()
    assert not old_config(tmp_path).exists()
    assert str(old_root(tmp_path)) in console.text


def test_folders_named_in_the_settings_are_listed_and_kept(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    loras = tmp_path / "LoRA"
    loras.mkdir()
    images = tmp_path / "Pictures" / "anima"
    images.mkdir(parents=True)
    settings(app, library_dirs=[str(loras)], images_dir=str(images), lora_output_dir=None)
    console = Console("delete")

    run(tmp_path, console)

    assert loras.is_dir()
    assert images.is_dir()
    assert str(loras) in console.text
    assert str(images) in console.text


def test_a_data_folder_chosen_elsewhere_is_named_and_kept(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    elsewhere = tmp_path / "big-disk" / "anima"
    (elsewhere / "venv").mkdir(parents=True)
    console = Console("delete")

    run(tmp_path, console, ANIMA_MERGER_DATA_DIR=str(elsewhere))

    assert not app.exists()
    assert (elsewhere / "venv").is_dir()
    assert str(elsewhere) in console.text


def test_tool_caches_are_named_and_kept(tmp_path: Path) -> None:
    an_app(tmp_path)
    pip_cache = tmp_path / ".cache" / "pip"
    pip_cache.mkdir(parents=True)
    console = Console("delete")

    run(tmp_path, console)

    assert pip_cache.is_dir()
    assert str(pip_cache) in console.text


def test_nothing_else_is_accepted_after_the_option(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    console = Console("delete")

    assert run(tmp_path, console, "gui") == EXIT_FAILED

    assert app.is_dir()


def test_a_folder_without_the_launcher_is_not_deleted(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    (app / "launcher.py").unlink()
    console = Console("delete")

    assert run(tmp_path, console) == EXIT_FAILED

    assert app.is_dir()


def test_a_linked_data_folder_loses_only_the_link(tmp_path: Path) -> None:
    app = an_app(tmp_path, git=True)
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.txt").write_text("mine", encoding="utf-8")
    real_data = app / "data"
    real_data.rename(tmp_path / "moved")
    real_data.symlink_to(target, target_is_directory=True)

    run(tmp_path, Console("delete"))

    assert not real_data.exists()
    assert (target / "keep.txt").is_file()


def test_a_failed_deletion_names_what_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = an_app(tmp_path)

    def refuse(path: object, *args: object, **kwargs: object) -> None:
        raise PermissionError("busy")

    monkeypatch.setattr(shutil, "rmtree", refuse)
    console = Console("delete")

    assert run(tmp_path, console) == EXIT_FAILED

    assert app.is_dir()
    assert str(app) in console.text
    assert "by hand" in console.text


def test_external_folders_reads_only_absolute_paths(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    inside = app / "data" / "generated"
    settings(
        app,
        library_dirs=[str(tmp_path / "LoRA"), "relative", 5],
        images_dir=str(inside),
        checkpoint_output_dir=str(tmp_path / "out"),
        data_dir=None,
    )

    found = external_folders(app / "data" / "config" / "settings.json", app / "data")

    assert found == (tmp_path / "LoRA", tmp_path / "out")


@pytest.mark.parametrize("text", ["not json", "[1, 2]", '{"library_dirs": "x"}'])
def test_external_folders_of_an_odd_settings_file_are_none(tmp_path: Path, text: str) -> None:
    app = an_app(tmp_path)
    (app / "data" / "config" / "settings.json").write_text(text, encoding="utf-8")

    assert external_folders(app / "data" / "config" / "settings.json", app / "data") == ()


def test_external_folders_without_a_settings_file_are_none(tmp_path: Path) -> None:
    assert external_folders(tmp_path / "missing.json", tmp_path) == ()


def test_the_plan_of_a_git_checkout_keeps_the_app_folder(tmp_path: Path) -> None:
    app = an_app(tmp_path, git=True)

    plan = plan_uninstall(app, {}, tmp_path, "linux")

    assert plan.app_items == ()
    assert plan.deleted == (app / "data",)
    assert plan.git_checkout


def test_the_home_folder_is_never_the_app_folder(tmp_path: Path) -> None:
    (tmp_path / "launcher.py").write_text("#", encoding="utf-8")
    (tmp_path / "data").mkdir()
    console = Console("delete")

    assert (
        launch(
            (UNINSTALL,),
            tmp_path,
            {},
            tmp_path,
            platform="linux",
            run_app=console.run_app,
            out=console.out.append,
            err=console.err.append,
            ask=console.ask,
            interactive=lambda: True,
        )
        == EXIT_FAILED
    )
    assert (tmp_path / "data").is_dir()


def test_other_things_in_the_app_folder_stay_with_the_folder(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    mine = app / "my_loras"
    mine.mkdir()
    (mine / "style.safetensors").write_bytes(b"x")
    settings(app, library_dirs=[str(mine)])
    console = Console("delete")

    assert run(tmp_path, console) == 0

    assert (mine / "style.safetensors").is_file()
    assert not (app / "data").exists()
    assert not (app / "launcher.py").exists()
    assert not (app / "src").exists()
    assert str(mine) in console.text


def test_a_data_folder_chosen_inside_the_app_but_outside_data_stays(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    chosen = app / "bigdata"
    (chosen / "venv").mkdir(parents=True)

    run(tmp_path, Console("delete"), ANIMA_MERGER_DATA_DIR=str(chosen))

    assert (chosen / "venv").is_dir()


@pytest.mark.parametrize("where", ["data", "library"])
def test_a_folder_of_the_user_in_an_old_folder_stops_everything(tmp_path: Path, where: str) -> None:
    app = an_app(tmp_path)
    an_old_install(tmp_path)
    if where == "data":
        environment = {"ANIMA_MERGER_DATA_DIR": str(old_root(tmp_path))}
    else:
        settings(app, library_dirs=[str(old_root(tmp_path) / "loras")])
        environment = {}
    console = Console("delete")

    assert run(tmp_path, console, **environment) == EXIT_FAILED

    assert old_root(tmp_path).is_dir()
    assert (app / "data").is_dir()
    assert console.questions == []
    assert "Move it" in console.text


def test_a_folder_of_the_user_holding_an_old_folder_does_not_stop_it(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    an_old_install(tmp_path)
    settings(app, checkpoint_output_dir=str(tmp_path))

    assert run(tmp_path, Console("delete")) == 0

    assert not old_root(tmp_path).exists()


def test_a_link_inside_data_loses_only_the_link(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    target = tmp_path / "LoRA"
    target.mkdir()
    (target / "keep.safetensors").write_bytes(b"x")
    (app / "data" / "loras").symlink_to(target, target_is_directory=True)

    run(tmp_path, Console("delete"))

    assert (target / "keep.safetensors").is_file()


def test_a_dangling_link_as_data_goes(tmp_path: Path) -> None:
    app = an_app(tmp_path, git=True)
    shutil.rmtree(app / "data")
    (app / "data").symlink_to(tmp_path / "gone", target_is_directory=True)

    assert run(tmp_path, Console("delete")) == 0

    assert not os.path.lexists(app / "data")


def test_read_only_files_are_deleted_too(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    objects = app / "data" / "sd-scripts" / ".git" / "objects"
    objects.mkdir(parents=True)
    packed = objects / "pack"
    packed.write_bytes(b"x")
    packed.chmod(0o444)
    objects.chmod(0o555)

    assert run(tmp_path, Console("delete")) == 0

    assert not app.exists()


def test_a_failure_after_the_old_folders_names_what_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    an_app(tmp_path)
    an_old_install(tmp_path)
    real = shutil.rmtree

    def refuse_data(path: object, *args: object, **kwargs: object) -> None:
        if Path(str(path)).name == "data":
            raise PermissionError("busy")
        real(path, *args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(shutil, "rmtree", refuse_data)
    console = Console("delete")

    assert run(tmp_path, console) == EXIT_FAILED

    assert "Already deleted" in console.text
    assert str(old_root(tmp_path)) in console.text
    assert "Still there" in console.text


def test_ctrl_c_while_deleting_says_what_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = an_app(tmp_path)

    def interrupt(path: object, *args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(shutil, "rmtree", interrupt)
    console = Console("delete")

    assert run(tmp_path, console) == EXIT_FAILED

    assert "interrupted" in console.text
    assert str(app / "data") in console.text
    assert "resume the installation" not in console.text


def test_ctrl_c_at_the_question_deletes_nothing(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    console = Console()

    def interrupt(question: str) -> str:
        raise KeyboardInterrupt

    console.ask = interrupt  # type: ignore[method-assign]

    assert run(tmp_path, console) == 0

    assert (app / "data").is_dir()
    assert "Nothing was deleted" in console.text


def test_a_folder_with_only_a_copy_of_the_launcher_is_not_deleted(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    shutil.rmtree(app / "src")
    console = Console("delete")

    assert run(tmp_path, console) == EXIT_FAILED

    assert (app / "data").is_dir()


def test_a_git_file_marks_a_checkout_too(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    (app / ".git").write_text("gitdir: /elsewhere\n", encoding="utf-8")

    run(tmp_path, Console("delete"))

    assert (app / "launcher.py").is_file()
    assert not (app / "data").exists()


def test_a_bad_data_folder_variable_does_not_block_uninstalling(tmp_path: Path) -> None:
    app = an_app(tmp_path)

    assert run(tmp_path, Console("delete"), ANIMA_MERGER_DATA_DIR="relative/path") == 0

    assert not app.exists()


def test_every_folder_of_the_settings_is_named() -> None:
    from anima_merger.runtime.settings import Settings  # noqa: PLC0415 - needs pydantic

    folders = {
        name
        for name, field in Settings.model_fields.items()
        if "Path" in str(field.annotation) and name != "data_dir"
    }

    assert folders == set(FOLDER_FIELDS) | set(FOLDER_LISTS)


def test_a_damaged_data_folder_setting_does_not_block_uninstalling(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    settings(app, data_dir=5)

    assert run(tmp_path, Console("delete")) == 0

    assert not app.exists()


def test_an_app_folder_that_cannot_be_removed_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = an_app(tmp_path)

    def refuse(self: Path) -> None:
        raise PermissionError("busy")

    monkeypatch.setattr(Path, "rmdir", refuse)
    console = Console("delete")

    assert run(tmp_path, console) == 0

    assert app.is_dir()
    assert not (app / "data").exists()
    assert "delete it by hand" in console.text


def test_deleting_from_inside_the_app_folder_leaves_it_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = an_app(tmp_path)
    monkeypatch.chdir(app)

    assert run(tmp_path, Console("delete")) == 0

    assert not app.exists()
    assert Path.cwd() == tmp_path.resolve()


def menu_entry_of(home: Path, app: Path) -> Path:
    entry = menu_entry_path({}, home)
    entry.parent.mkdir(parents=True, exist_ok=True)
    entry.write_text(entry_text(app, "/usr/bin/python3"), encoding="utf-8")
    return entry


@pytest.mark.parametrize("git", [False, True])
def test_the_menu_entry_of_this_app_is_listed_and_deleted(tmp_path: Path, git: bool) -> None:
    app = an_app(tmp_path, git=git)
    entry = menu_entry_of(tmp_path, app)
    console = Console("delete")

    assert run(tmp_path, console) == 0

    assert not entry.exists()
    assert str(entry) in console.text.split("Type")[0]


def test_the_menu_entry_of_another_copy_stays(tmp_path: Path) -> None:
    an_app(tmp_path)
    entry = menu_entry_of(tmp_path, tmp_path / "other")
    console = Console("delete")

    assert run(tmp_path, console) == 0

    assert entry.exists()
    assert str(entry) not in console.text


def test_no_answer_keeps_the_menu_entry(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    entry = menu_entry_of(tmp_path, app)

    assert run(tmp_path, Console("no")) == 0

    assert entry.exists()


def test_a_menu_entry_that_cannot_be_removed_does_not_stop_uninstalling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = an_app(tmp_path)
    entry = menu_entry_of(tmp_path, app)
    real = uninstall_module.remove_path

    def refuse_the_entry(path: Path) -> None:
        if path == entry:
            raise PermissionError("read-only")
        real(path)

    monkeypatch.setattr(uninstall_module, "remove_path", refuse_the_entry)
    console = Console("delete")

    assert run(tmp_path, console) == 0

    assert not app.exists()
    assert entry.exists()
    assert any(str(entry) in line and "by hand" in line for line in console.out)


@pytest.mark.skipif(sys.platform == "win32", reason="folder permissions are a Unix matter")
def test_a_link_in_a_read_only_folder_never_changes_its_target(tmp_path: Path) -> None:
    app = an_app(tmp_path)
    outside = tmp_path / "outside.txt"
    outside.write_text("keep", encoding="utf-8")
    outside.chmod(0o444)
    locked = app / "data" / "locked"
    locked.mkdir()
    (locked / "link").symlink_to(outside)
    locked.chmod(0o555)

    assert run(tmp_path, Console("delete")) == 0

    assert not app.exists()
    assert outside.read_text(encoding="utf-8") == "keep"
    assert outside.stat().st_mode & 0o777 == 0o444
