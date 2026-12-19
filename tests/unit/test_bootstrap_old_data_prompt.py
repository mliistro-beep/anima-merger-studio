"""What the launcher asks about the data of an earlier version, and its options for them."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest

from anima_merger.bootstrap import launch as launch_module
from anima_merger.bootstrap.hardware import Gpu, Hardware
from anima_merger.bootstrap.launch import EXIT_FAILED, launch
from anima_merger.bootstrap.plan import InstallPlan


class Console:
    def __init__(self, *answers: str, interactive: bool = True) -> None:
        self.answers: Iterator[str] = iter(answers)
        self.interactive = interactive
        self.out: list[str] = []
        self.err: list[str] = []
        self.questions: list[str] = []
        self.started: list[tuple[str, ...]] = []

    def ask(self, question: str) -> str:
        self.questions.append(question)
        try:
            return next(self.answers)
        except StopIteration:
            raise EOFError from None

    def run_app(self, command: object, environment: object) -> int:
        self.started.append(tuple(command))  # type: ignore[arg-type]
        return 0

    @property
    def text(self) -> str:
        return "\n".join(self.out + self.err)


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(launch_module, "find_python", lambda: "/usr/bin/python3.12")
    monkeypatch.setattr(launch_module, "find_git", lambda: "/usr/bin/git")
    card = Gpu(0, "RTX 3060", 12288)
    monkeypatch.setattr(launch_module, "detect_hardware", lambda folder: Hardware((card,), 10**12))
    plan = InstallPlan((), ())
    monkeypatch.setattr(launch_module, "plan_install", lambda paths, request: plan)
    (tmp_path / "app").mkdir()
    return tmp_path


def old_root(home: Path) -> Path:
    return home / ".local" / "share" / "anima-merger-studio"


def old_config(home: Path) -> Path:
    return home / ".config" / "anima-merger-studio"


def new_root(home: Path) -> Path:
    return home / "app" / "data"


def an_old_install(home: Path) -> None:
    (old_root(home) / "venv").mkdir(parents=True)
    (old_root(home) / "library.json").write_text('{"loras": []}', encoding="utf-8")
    old_config(home).mkdir(parents=True)
    (old_config(home) / "settings.json").write_text('{"data_dir": null}', encoding="utf-8")


def start(home: Path, console: Console, *arguments: str, **environment: str) -> int:
    return launch(
        arguments,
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


def test_without_old_data_nothing_is_asked(home: Path) -> None:
    console = Console()

    assert start(home, console) == 0

    assert console.questions == []
    assert len(console.started) == 1


def test_old_data_are_listed_and_copied_when_the_user_says_yes(home: Path) -> None:
    an_old_install(home)
    console = Console("y", "n")

    assert start(home, console) == 0

    assert str(old_root(home)) in console.text
    assert str(old_config(home)) in console.text
    assert (new_root(home) / "library.json").is_file()
    assert (new_root(home) / "config" / "settings.json").is_file()
    assert old_root(home).is_dir()
    assert "--remove-old-data" in console.text
    assert len(console.started) == 1


def test_italian_answers_are_understood(home: Path) -> None:
    an_old_install(home)
    console = Console("sì", "no")

    start(home, console)

    assert (new_root(home) / "library.json").is_file()


def test_an_unclear_answer_is_asked_again(home: Path) -> None:
    an_old_install(home)
    console = Console("maybe", "y", "")

    start(home, console)

    assert len(console.questions) == 3
    assert (new_root(home) / "library.json").is_file()


def test_the_removal_is_offered_after_the_copy_and_done_on_yes(home: Path) -> None:
    an_old_install(home)
    (home / ".cache" / "pip").mkdir(parents=True)
    console = Console("y", "y")

    assert start(home, console) == 0

    assert "cannot be undone" in console.questions[1]
    assert not old_root(home).exists()
    assert not old_config(home).exists()
    assert str(home / ".cache" / "pip") in console.text


def test_the_removal_is_not_done_without_an_answer(home: Path) -> None:
    an_old_install(home)
    console = Console("y")

    start(home, console)

    assert old_root(home).is_dir()


def test_no_starts_without_the_old_data_and_is_not_asked_again(home: Path) -> None:
    an_old_install(home)
    console = Console("n")

    assert start(home, console) == 0

    assert not (new_root(home) / "library.json").exists()
    assert "--move-old-data" in console.text
    again = Console()
    assert start(home, again) == 0
    assert again.questions == []


def test_without_a_terminal_the_launcher_stops_and_names_the_options(home: Path) -> None:
    an_old_install(home)
    console = Console(interactive=False)

    assert start(home, console) == EXIT_FAILED

    assert "--move-old-data" in console.text
    assert "--start-fresh" in console.text
    assert console.started == []


def test_an_answer_that_never_comes_stops_like_no_terminal(home: Path) -> None:
    an_old_install(home)
    console = Console()

    assert start(home, console) == EXIT_FAILED

    assert "--start-fresh" in console.text


def test_move_old_data_copies_without_asking_to_copy(home: Path) -> None:
    an_old_install(home)
    console = Console(interactive=False)

    assert start(home, console, "--move-old-data", "gui") == 0

    assert (new_root(home) / "library.json").is_file()
    assert old_root(home).is_dir()
    assert console.started[0][-1] == "gui"
    assert "--move-old-data" not in console.started[0]


def test_move_old_data_never_replaces_settings_already_there(home: Path) -> None:
    an_old_install(home)
    settings = new_root(home) / "config" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(json.dumps({"mine": True}), encoding="utf-8")
    console = Console()

    assert start(home, console, "--move-old-data") == EXIT_FAILED

    assert json.loads(settings.read_text(encoding="utf-8")) == {"mine": True}
    assert str(settings) in console.text


def test_move_old_data_without_old_data_says_so(home: Path) -> None:
    console = Console()

    assert start(home, console, "--move-old-data") == EXIT_FAILED

    assert "no data of an earlier version" in console.text


def test_start_fresh_starts_without_asking(home: Path) -> None:
    an_old_install(home)
    console = Console(interactive=False)

    assert start(home, console, "--start-fresh") == 0

    assert console.questions == []
    assert not (new_root(home) / "library.json").exists()
    assert len(console.started) == 1


def test_remove_old_data_asks_then_removes_without_starting_the_app(home: Path) -> None:
    an_old_install(home)
    start(home, Console("y", "n"))
    console = Console("y")

    assert start(home, console, "--remove-old-data") == 0

    assert not old_root(home).exists()
    assert console.started == []


def test_remove_old_data_keeps_them_on_no(home: Path) -> None:
    an_old_install(home)
    console = Console("n")

    assert start(home, console, "--remove-old-data") == 0

    assert old_root(home).is_dir()


def test_remove_old_data_without_a_terminal_removes_nothing(home: Path) -> None:
    an_old_install(home)
    console = Console(interactive=False)

    assert start(home, console, "--remove-old-data") == EXIT_FAILED

    assert old_root(home).is_dir()


def test_remove_old_data_never_removes_the_data_folder_in_use(home: Path) -> None:
    an_old_install(home)
    console = Console("delete")

    code = start(home, console, "--remove-old-data", ANIMA_MERGER_DATA_DIR=str(old_root(home)))

    assert code == EXIT_FAILED
    assert old_root(home).is_dir()


def test_with_a_data_folder_chosen_by_variable_nothing_is_asked(home: Path) -> None:
    an_old_install(home)
    console = Console()

    assert start(home, console, ANIMA_MERGER_DATA_DIR=str(home / "mine")) == 0

    assert console.questions == []


def test_an_option_with_another_data_folder_chosen_says_why_it_cannot_work(home: Path) -> None:
    an_old_install(home)
    console = Console()

    code = start(home, console, "--start-fresh", ANIMA_MERGER_DATA_DIR=str(home / "mine"))

    assert code == EXIT_FAILED
    assert "ANIMA_MERGER_DATA_DIR" in console.text


def test_remove_old_data_without_old_data_says_so(home: Path) -> None:
    console = Console()

    assert start(home, console, "--remove-old-data") == 0

    assert "no data of an earlier version" in console.text


def test_answers_that_never_become_clear_stop_like_no_answer(home: Path) -> None:
    an_old_install(home)
    console = Console(*["maybe"] * 10)

    assert start(home, console) == EXIT_FAILED

    assert len(console.questions) == 5


def test_removing_data_never_copied_needs_the_word_delete(home: Path) -> None:
    an_old_install(home)
    start(home, Console(), "--start-fresh")
    console = Console("y")

    assert start(home, console, "--remove-old-data") == 0

    assert "NOT copied" in console.text
    assert old_root(home).is_dir()
    sure = Console("delete")
    assert start(home, sure, "--remove-old-data") == 0
    assert not old_root(home).exists()


def test_the_removal_names_what_is_not_copied(home: Path) -> None:
    an_old_install(home)
    (old_root(home) / "my notes.txt").write_text("mine", encoding="utf-8")
    console = Console("y", "n")

    start(home, console)

    assert "my notes.txt" in console.text
    assert "installed in another way" in console.text


def test_the_removal_is_refused_when_copied_links_point_into_the_old_folders(home: Path) -> None:
    an_old_install(home)
    (old_root(home) / "logs").mkdir()
    (old_root(home) / "logs" / "a.log").write_text("x", encoding="utf-8")
    (old_root(home) / "logs" / "b.log").symlink_to(old_root(home) / "logs" / "a.log")
    console = Console("y", "y")

    start(home, console)

    assert old_root(home).is_dir()
    assert "links into the old folders" in console.text
    assert len(console.questions) == 1


def test_move_old_data_twice_only_says_they_are_there(home: Path) -> None:
    an_old_install(home)
    start(home, Console(interactive=False), "--move-old-data")
    console = Console(interactive=False)

    assert start(home, console, "--move-old-data") == 0

    assert "already in" in console.text
    assert len(console.started) == 1


def test_two_launcher_options_are_refused_before_anything_is_done(home: Path) -> None:
    an_old_install(home)
    console = Console()

    assert start(home, console, "--start-fresh", "--remove-old-data") == EXIT_FAILED

    assert console.started == []
    assert not (new_root(home) / "config").exists()


def test_remove_old_data_with_more_arguments_is_refused(home: Path) -> None:
    an_old_install(home)
    console = Console("delete")

    assert start(home, console, "--remove-old-data", "gui") == EXIT_FAILED

    assert old_root(home).is_dir()


def test_the_question_says_the_generated_images_are_copied_too(home: Path) -> None:
    an_old_install(home)
    console = Console("n")

    start(home, console)

    assert "the images you generated" in console.text
    assert "Images you generated stay" not in console.text
